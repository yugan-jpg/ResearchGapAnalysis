"""Explicit Phase 7 operations; no automatic pipeline orchestration."""
from contextlib import contextmanager
from math import ceil
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pymongo.errors import PyMongoError

from app.core.config import get_settings
from app.db.mongodb import get_database
from app.modules.claim_extraction.errors import (ClaimResponseValidationError, ClaimStorageError,
    LLMAuthenticationError, LLMConfigurationError, LLMProviderError, LLMRateLimitError, LLMTimeoutError)
from app.modules.embeddings.errors import EmbeddingError
from app.modules.embeddings.service import get_embedding_service
from app.modules.feasibility_checker.service import FeasibilityService
from app.modules.research_gap_analysis.deduplication_service import screen_saved_questions
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable
from app.modules.research_gap_analysis.jobs import WorkInProgress, failure_reason
from app.modules.research_gap_analysis.service import GapService
from app.schemas.research_gaps import (Assessment, AssessmentList, FeasibilityRequest, GapCategory,
    GapDeduplication, GapDedupScope, GapGenerateResponse, GapList, GapRecord, GapRequest, Identifier, Mode)

router = APIRouter(prefix="/research-gaps", tags=["research gaps and feasibility"])


@contextmanager
def errors():
    try:
        yield
    except EvidenceUnavailable as error:
        raise HTTPException(409, str(error), headers={"X-Evidence-Outcome": error.reason}) from error
    except WorkInProgress as error:
        raise HTTPException(409, str(error)) from error
    except ClaimResponseValidationError as error:
        raise HTTPException(502, "The model returned an invalid or unsupported structured response.",
                            headers={"X-Validation-Outcome": failure_reason(error)}) from error
    except LLMRateLimitError as error:
        headers = {"Retry-After": str(ceil(error.retry_after))} if error.retry_after is not None else {}
        if error.origin is not None:
            headers["X-Rate-Limit-Origin"] = error.origin
        raise HTTPException(429, "The current token budget or provider rate limit prevents this request.",
                            headers=headers) from error
    except LLMTimeoutError as error:
        raise HTTPException(504, "The model provider timed out. Retry later.") from error
    except (LLMConfigurationError, LLMAuthenticationError) as error:
        raise HTTPException(503, "The model provider is not configured or available.") from error
    except LLMProviderError as error:
        raise HTTPException(502, "The model provider is unavailable. Retry later.") from error
    except (PyMongoError, ClaimStorageError, RuntimeError) as error:
        raise HTTPException(503, "Research evidence or storage is unavailable.") from error


@router.post("/generate", response_model=GapGenerateResponse)
def generate(request: GapRequest):
    with errors():
        rows, reused = GapService(get_database(), get_settings()).generate(
            request.comparison_ids, request.provenance_mode,
            discovery_pathway=request.discovery_pathway, claim_refs=request.claim_refs)
        if reused:
            outcome = "reused_candidates" if rows else "reused_empty"
        else:
            outcome = "candidates_generated" if rows else "model_returned_empty"
        return GapGenerateResponse(candidates=rows, reused=reused, discovery_pathway=request.discovery_pathway,
            outcome=outcome,
            message="Candidates require scientific review." if rows else "The model returned no candidates for the supplied evidence.")


@router.get("", response_model=GapList)
def list_gaps(provenance_mode: Literal["genuine", "synthetic"] = "genuine",
              category: GapCategory | None = None, status: Literal["candidate"] | None = None,
              skip: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    with errors():
        db, settings = get_database(), get_settings()
        query = {"provenance_mode": provenance_mode}
        if category:
            query["$or"] = [{"primary_category": category.value}, {"additional_categories": category.value}]
        if status:
            query["status"] = status
        rows = list(db.research_gaps.find(query).sort("_id", 1).skip(skip).limit(limit))
        service = GapService(db, settings)
        return GapList(items=[service.get(r["gap_id"], provenance_mode) for r in rows], skip=skip, limit=limit)


@router.get("/{gap_id}", response_model=GapRecord)
def get_gap(gap_id: str, provenance_mode: Literal["genuine", "synthetic"] = "genuine"):
    with errors():
        record = GapService(get_database(), get_settings()).get(gap_id, provenance_mode)
        if record is None:
            raise HTTPException(404, "Candidate not found.")
        return record


@router.get("/{gap_id}/deduplication", response_model=GapDeduplication)
def deduplicate_gap(gap_id: str, provenance_mode: Mode = "genuine", scope: GapDedupScope = "all",
                    after: Identifier | None = Query(default=None), limit: int = Query(20, ge=1, le=50)):
    with errors():
        try:
            result = screen_saved_questions(get_database(), get_settings(), get_embedding_service(), gap_id,
                                            provenance_mode, scope, after, limit)
        except EmbeddingError as error:
            raise HTTPException(503, "The local embedding model could not evaluate question similarity.") from error
        if result is None:
            raise HTTPException(404, "Candidate not found.")
        return result


@router.post("/{gap_id}/assess", response_model=Assessment)
def assess(gap_id: str, request: FeasibilityRequest):
    with errors():
        result, _ = FeasibilityService(get_database(), get_settings()).assess(gap_id, request.provenance_mode)
        return result


@router.get("/{gap_id}/assessments", response_model=AssessmentList)
def list_assessments(gap_id: str, provenance_mode: Literal["genuine", "synthetic"] = "genuine",
                     status: Literal["processing", "completed", "failed"] | None = None,
                     skip: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    with errors():
        db = get_database()
        service = FeasibilityService(db, get_settings())
        if service.gaps.get(gap_id, provenance_mode) is None:
            raise HTTPException(404, "Candidate not found.")
        query = {"gap_id": gap_id, "provenance_mode": provenance_mode}
        if status:
            query["status"] = status
        rows = db.feasibility_assessments.find(query).sort("_id", 1).skip(skip).limit(limit)
        return AssessmentList(items=[service.present(r) for r in rows], skip=skip, limit=limit)
