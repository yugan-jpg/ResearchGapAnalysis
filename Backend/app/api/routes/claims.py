import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from pymongo.errors import PyMongoError

from app.core.config import get_settings
from app.db.mongodb import get_database
from app.modules.claim_extraction.errors import (
    ClaimExtractionError,
    ClaimResponseValidationError,
    ClaimStorageError,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    PaperNotFoundError,
)
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.claim_extraction.groq_verifier import GroqClaimVerifier
from app.modules.embeddings.service import get_embedding_service
from app.modules.claim_extraction.repository import ClaimRepository
from app.modules.claim_extraction.service import ClaimExtractionService
from app.schemas.claims import (
    ClaimExtractionErrorResponse,
    ClaimExtractionRequest,
    ClaimExtractionResponse,
    ClaimListResponse,
    ClaimProviderFailureDetails,
    ClaimRejectionCounts,
    ClaimResponse,
    ClaimVerificationRequest,
    ClaimVerificationResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/claims", tags=["claims"])


@router.post(
    "/extract/{paper_id}",
    response_model=ClaimExtractionResponse,
    responses={
        404: {"description": "Paper not found"},
        429: {"description": "Hosted LLM rate limit", "model": ClaimExtractionErrorResponse},
        502: {"description": "Hosted LLM response or provider failure", "model": ClaimExtractionErrorResponse},
        503: {"description": "Missing LLM configuration or database unavailable", "model": ClaimExtractionErrorResponse},
        504: {"description": "Hosted LLM timeout", "model": ClaimExtractionErrorResponse},
    },
)
async def extract_claims(paper_id: str, request: ClaimExtractionRequest) -> ClaimExtractionResponse | JSONResponse:
    """Extract evidence-grounded claims from a bounded number of paper chunks."""
    try:
        settings = get_settings()
        service = ClaimExtractionService(
            repository=ClaimRepository(get_database(), embedder=get_embedding_service() if settings.verifier_enabled else None),
            llm_client=QwenClaimClient(settings),
            model_name=settings.llm_model_name,
            verifier=GroqClaimVerifier(settings),
        )
        result = await run_in_threadpool(service.extract, paper_id, request.max_chunks, request.force,
                                         request.retry_failed, request.chunk_ids)
        return ClaimExtractionResponse(**result.__dict__)
    except PaperNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except (ClaimStorageError, PyMongoError, RuntimeError) as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The database is unavailable for claim extraction. Please retry.") from error
    except ClaimExtractionError as error:
        status_code = next((code for error_type, code in (
            (LLMConfigurationError, status.HTTP_503_SERVICE_UNAVAILABLE),
            (LLMRateLimitError, status.HTTP_429_TOO_MANY_REQUESTS),
            (LLMTimeoutError, status.HTTP_504_GATEWAY_TIMEOUT),
            ((LLMProviderError, ClaimResponseValidationError), status.HTTP_502_BAD_GATEWAY),
        ) if isinstance(error, error_type)), status.HTTP_422_UNPROCESSABLE_CONTENT)
        detail = error.public_detail or "Claim extraction could not complete. Review the chunk diagnostics."
        if error.chunk_failure is not None:
            response = ClaimExtractionErrorResponse.model_validate({"detail": detail, "diagnostics": error.chunk_failure})
            return JSONResponse(status_code=status_code, content=response.model_dump(mode="json"))
        raise HTTPException(status_code=status_code, detail=detail) from error
    except Exception as error:
        logger.error("Unexpected scientific claim extraction failure type=%s", type(error).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Claims could not be extracted safely. Please try again.") from error


@router.post(
    "/verify/{paper_id}",
    response_model=ClaimVerificationResponse,
    responses={
        404: {"description": "Paper not found"},
        503: {"description": "Database unavailable"},
    },
)
async def verify_existing_claims(
    paper_id: str, request: ClaimVerificationRequest
) -> ClaimVerificationResponse:
    """Add Groq verification metadata to stored claims without re-extracting."""
    try:
        settings = get_settings()
        service = ClaimExtractionService(
            repository=ClaimRepository(get_database(), embedder=get_embedding_service() if settings.verifier_enabled else None),
            llm_client=QwenClaimClient(settings),
            model_name=settings.llm_model_name,
            verifier=GroqClaimVerifier(settings),
        )
        result = await run_in_threadpool(service.verify_existing, paper_id, request.limit, request.force)
        return ClaimVerificationResponse(**result.__dict__)
    except PaperNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except (ClaimStorageError, PyMongoError, RuntimeError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The database is unavailable for claim verification. Please retry.",
        ) from error
    except Exception as error:
        logger.exception("Claim verification failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Claims could not be verified safely. Please try again.",
        ) from error


@router.get("/chunks/{paper_id}", tags=["claims"])
def list_chunk_extraction_states(
    paper_id: str, extraction_status: Literal["pending", "failed", "completed"] | None = None,
    skip: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200),
):
    """Inspect chunk extraction states without returning paper text."""
    try:
        database = get_database()
        ClaimRepository(database).ensure_paper(paper_id)
        query = {"paper_id": paper_id}
        if extraction_status == "pending":
            query["claim_extraction_status"] = {"$in": [None, "pending"]}
        elif extraction_status:
            query["claim_extraction_status"] = extraction_status
        projection = {"_id": 0, "chunk_id": 1, "chunk_index": 1, "page_number": 1,
                      "claim_extraction_status": 1, "claim_extraction_failure_reason": 1,
                      "claim_extraction_failure_diagnostics": 1, "claim_extraction_rejected_count": 1,
                      "claim_extraction_rejection_counts": 1}
        chunks = list(database.paper_chunks.find(query, projection).sort("chunk_index", 1).skip(skip).limit(limit))
        for chunk in chunks:
            chunk["claim_extraction_status"] = chunk.get("claim_extraction_status") or "pending"
            for key, model in (("claim_extraction_failure_diagnostics", ClaimProviderFailureDetails),
                               ("claim_extraction_rejection_counts", ClaimRejectionCounts)):
                if key in chunk:
                    try:
                        chunk[key] = model.model_validate(chunk[key]).model_dump(mode="json")
                    except ValidationError:
                        # Historical or manually repaired rows can lack usable diagnostics.
                        del chunk[key]
        return {"paper_id": paper_id, "chunks": chunks, "total": database.paper_chunks.count_documents(query),
                "skip": skip, "limit": limit}
    except PaperNotFoundError as error:
        raise HTTPException(status_code=404, detail="Paper not found.") from error
    except (ClaimStorageError, PyMongoError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail="The database is unavailable for chunk status retrieval.") from error


@router.get(
    "/{paper_id}",
    response_model=ClaimListResponse,
    responses={404: {"description": "Paper not found"}, 503: {"description": "Database unavailable"}},
)
def list_claims(paper_id: str, skip: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200)) -> ClaimListResponse:
    """Retrieve previously verified claims for one paper without invoking the LLM."""
    try:
        repository = ClaimRepository(get_database())
        repository.ensure_paper(paper_id)
        claims, total = repository.list_claims(paper_id, skip, limit)
        return ClaimListResponse(
            paper_id=paper_id,
            claims=[ClaimResponse(**claim) for claim in claims],
            total=total,
            skip=skip,
            limit=limit,
        )
    except PaperNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except (ClaimStorageError, PyMongoError, RuntimeError) as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The database is unavailable for claim retrieval. Please retry.") from error
    except Exception as error:
        logger.exception("Claim retrieval failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Claims could not be retrieved safely. Please try again.") from error
