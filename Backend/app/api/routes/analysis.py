"""Phase 9 run admission, progress, continuation and ranked results."""

from contextlib import contextmanager

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pymongo.errors import PyMongoError

from app.api.routes.papers import upload_paper
from app.core.config import get_settings
from app.db.mongodb import get_database
from app.modules.pipeline.service import AnalysisConflict, AnalysisNotFound, PipelineService
from app.schemas.pipeline import AnalysisOptions, AnalysisProgress, AnalysisResults, AnalysisStart
from app.schemas.research_gaps import Identifier

router = APIRouter(prefix="/analysis", tags=["analysis pipeline"])


def _service():
    return PipelineService(get_database(), get_settings())


@contextmanager
def _errors():
    try:
        yield
    except AnalysisNotFound as error:
        raise HTTPException(404, "The analysis run or a selected paper was not found.") from error
    except AnalysisConflict as error:
        headers = {"Retry-After": str(error.retry_after_seconds)} if error.retry_after_seconds else None
        raise HTTPException(429 if headers else 409, {"code": error.reason}, headers=headers) from error
    except PyMongoError as error:
        raise HTTPException(503, "Analysis storage is unavailable.") from error


@router.post("", status_code=202, response_model=AnalysisProgress)
def start(request: AnalysisStart, tasks: BackgroundTasks):
    """Schedule a bounded analysis of one to three reviewed papers."""
    with _errors():
        service = _service()
        progress = service.create(request)
    tasks.add_task(service.execute, progress.run_id)
    return progress


@router.post("/upload", status_code=202, response_model=AnalysisProgress)
async def upload_and_start(tasks: BackgroundTasks, file: UploadFile = File(), options: AnalysisOptions = Depends()):
    """Ingest one PDF, then wait for provenance review or reuse an already reviewed duplicate."""
    try:
        paper = await upload_paper(file)
        paper_id = paper.paper_id
    except HTTPException as error:
        if error.status_code != 409 or not isinstance(error.detail, dict) or not error.detail.get("paper_id"):
            raise
        paper_id = error.detail["paper_id"]
    request = AnalysisStart(paper_ids=[paper_id], **options.model_dump())
    with _errors():
        service = await run_in_threadpool(_service)
        progress = await run_in_threadpool(service.create, request, uploaded=True)
    if progress.status == "queued":
        tasks.add_task(service.execute, progress.run_id)
    return progress


@router.get("/{run_id}", response_model=AnalysisProgress)
def progress(run_id: Identifier):
    """Poll current progress, including resumable interruptions and quota waits."""
    with _errors():
        return _service().progress(run_id)


@router.post("/{run_id}/continue", status_code=202, response_model=AnalysisProgress)
def resume(run_id: Identifier, tasks: BackgroundTasks, critic_assessment_id: Identifier | None = None):
    """Continue one bounded pass or attach a completed standalone critic revision."""
    with _errors():
        service = _service()
        if critic_assessment_id is not None:
            return service.apply_critic_assessment(run_id, critic_assessment_id)
        progress = service.continuation(run_id)
    tasks.add_task(service.execute, run_id)
    return progress


@router.get("/{run_id}/results", response_model=AnalysisResults)
def results(run_id: Identifier):
    """Read current ranked candidates and their evidence even during a partial run."""
    with _errors():
        return _service().results(run_id)
