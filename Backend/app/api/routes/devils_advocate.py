"""Explicit Phase 8 evaluation and audit endpoints."""

from fastapi import APIRouter, HTTPException, Query, Response

from app.api.routes.research_gaps import errors
from app.core.config import get_settings
from app.db.mongodb import get_database
from app.modules.devils_advocate.service import CriticNotFound, CriticService
from app.schemas.devils_advocate import CriticAssessment, CriticAssessmentList, CriticRequest, ExecutionStatus, Verdict
from app.schemas.research_gaps import Identifier, Mode

router = APIRouter(prefix="/research-gaps", tags=["devil's advocate"])


@router.post("/{gap_id}/devils-advocate", response_model=CriticAssessment, responses={
    404: {"description": "Candidate or prior assessment not found"},
    409: {"description": "Stale evidence, context budget exceeded, or assessment in progress"},
    429: {"model": CriticAssessment, "description": "Local quota or provider rate limit"},
    502: {"model": CriticAssessment, "description": "Invalid or failed model response"},
    503: {"model": CriticAssessment, "description": "Retrieval, storage, or provider unavailable"},
    504: {"model": CriticAssessment, "description": "Provider deadline exceeded"},
})
def assess(gap_id: Identifier, request: CriticRequest, response: Response):
    """Evaluate one saved candidate. Supply its prior assessment ID to refresh a corpus snapshot."""
    with errors():
        try:
            assessment, reused = CriticService(get_database(), get_settings()).assess(
                gap_id, request.provenance_mode, request.reevaluate_from, debate=request.debate)
        except CriticNotFound as error:
            raise HTTPException(404, str(error)) from error
    response.headers["X-Assessment-ID"] = assessment.assessment_id
    response.headers["X-Assessment-Reused"] = str(reused).lower()
    if assessment.retry_after_seconds is not None:
        response.headers["Retry-After"] = str(assessment.retry_after_seconds)
    status = {"completed": 200, "incomplete": 409, "stale": 409, "unavailable": 503, "failed": 502}
    failure = {"rate_limited": 429, "provider_timeout": 504, "storage_unavailable": 503, "internal_failure": 500}
    response.status_code = failure.get(assessment.failure_reason, status[assessment.status])
    return assessment


@router.get("/{gap_id}/devils-advocate/assessments", response_model=CriticAssessmentList)
def list_assessments(gap_id: Identifier, provenance_mode: Mode = "genuine", status: ExecutionStatus | None = None,
                     verdict: Verdict | None = None, after: Identifier | None = Query(default=None),
                     limit: int = Query(20, ge=1, le=50)):
    """Read a bounded page of assessment history, including freshness as observed on this read."""
    with errors():
        try:
            return CriticService(get_database(), get_settings()).list(gap_id, provenance_mode, status, verdict, after, limit)
        except CriticNotFound as error:
            raise HTTPException(404, str(error)) from error


@router.get("/{gap_id}/devils-advocate/assessments/{assessment_id}", response_model=CriticAssessment)
def get_assessment(gap_id: Identifier, assessment_id: Identifier, provenance_mode: Mode = "genuine"):
    """Read an assessment with source citations and audit information."""
    with errors():
        try:
            return CriticService(get_database(), get_settings()).get(assessment_id, provenance_mode, gap_id)
        except CriticNotFound as error:
            raise HTTPException(404, str(error)) from error
