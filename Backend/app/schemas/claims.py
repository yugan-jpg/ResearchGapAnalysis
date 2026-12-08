from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.modules.claim_extraction.errors import ProviderFailureCategory, SAFE_PROVIDER_ERROR_CODES


class ClaimCategory(str, Enum):
    FINDING = "finding"
    METHODOLOGY = "methodology"
    LIMITATION = "limitation"
    UNCERTAINTY = "uncertainty"
    ASSUMPTION = "assumption"
    FUTURE_RESEARCH = "future_research"


class VerificationVerdict(str, Enum):
    ACCEPTED = "accepted"
    REVIEW = "review"
    REJECTED = "rejected"


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_text: str = Field(min_length=3, max_length=4_000)
    category: ClaimCategory
    supporting_evidence: str = Field(min_length=3, max_length=6_000)


class LLMClaimPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ExtractedClaim] = Field(max_length=20)


class ClaimExtractionRequest(BaseModel):
    max_chunks: int = Field(default=25, ge=1, le=100)
    force: bool = False
    retry_failed: bool = False
    chunk_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)


class ClaimVerificationRequest(BaseModel):
    limit: int = Field(default=25, ge=1, le=100)
    force: bool = False


class ClaimResponse(BaseModel):
    claim_id: str
    paper_id: str
    chunk_id: str
    page_number: int
    claim_text: str
    category: ClaimCategory
    supporting_evidence: str
    created_at: datetime
    verification_status: str = "pending"
    reverification_required: bool = False
    verification_verdict: VerificationVerdict | None = None
    factual_verdict: VerificationVerdict | None = None
    evidence_supported: bool | None = None
    numerical_consistency: bool | None = None
    completeness: bool | None = None
    category_correct: bool | None = None
    verification_explanation: str | None = None
    verifier_model: str | None = None
    verification_attempted_at: datetime | None = None
    verification_failure_reason: str | None = None
    verified_at: datetime | None = None
    duplicate_of_claim_id: str | None = None
    duplicate_type: str | None = None
    duplicate_similarity: float | None = None
    duplicate_explanation: str | None = None
    duplicate_candidate_id: str | None = None
    duplicate_assessment: str | None = None
    source_references: list[dict] = Field(default_factory=list)


class ClaimProviderFailureDetails(BaseModel):
    upstream_status: int | None = Field(default=None, ge=100, le=599)
    provider_error_code: str | None = None
    failure_category: ProviderFailureCategory | None = None
    attempt_count: int | None = Field(default=None, ge=0)

    @field_validator("provider_error_code", mode="before")
    @classmethod
    def allowlisted_provider_error_code(cls, value):
        return value if isinstance(value, str) and value in SAFE_PROVIDER_ERROR_CODES else None


class ClaimExtractionFailure(ClaimProviderFailureDetails):
    chunk_id: str
    reason: str


class ClaimExtractionErrorResponse(BaseModel):
    detail: str
    diagnostics: ClaimExtractionFailure | None = None


class ClaimRejectionCounts(BaseModel):
    evidence_mismatch: int = Field(ge=0)
    incomplete_claim: int = Field(ge=0)


class ClaimChunkRejections(ClaimRejectionCounts):
    chunk_id: str


class ClaimExtractionResponse(BaseModel):
    paper_id: str
    processed_chunks: int
    accepted_claims: int
    duplicate_claims: int
    rejected_claims: int
    remaining_chunks: int
    claims: list[ClaimResponse]
    generated_claims: int = 0
    stored_claims: int = 0
    extraction_rejections: int = 0
    chunk_rejections: list[ClaimChunkRejections] = Field(default_factory=list)
    exact_duplicates_skipped: int = 0
    semantic_duplicates_flagged: int = 0
    partial_overlaps_flagged: int = 0
    verification_accepted: int = 0
    verification_review: int = 0
    verification_rejected: int = 0
    verification_unavailable: int = 0
    failed_chunks: list[ClaimExtractionFailure] = Field(default_factory=list)


class ClaimListResponse(BaseModel):
    paper_id: str
    claims: list[ClaimResponse]
    total: int
    skip: int
    limit: int


class ClaimVerificationResponse(BaseModel):
    paper_id: str
    processed_claims: int
    accepted_claims: int
    review_claims: int
    rejected_claims: int
    unavailable_claims: int
    claims: list[ClaimResponse]
