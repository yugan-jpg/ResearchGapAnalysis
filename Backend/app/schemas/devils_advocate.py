"""Phase 8 request, evidence, scientific output, and assessment contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.research_gaps import DiscoveryPathway, Identifier, Mode

Verdict = Literal["supported", "requires_revision", "insufficient_evidence", "rejected"]
ExecutionStatus = Literal["processing", "completed", "incomplete", "unavailable", "failed", "stale"]
RetrievalStatus = Literal["complete", "empty", "incomplete", "failed"]
FeasibilityStatus = Literal["included", "unavailable", "omitted_for_budget"]
SourceRole = Literal[
    "primary_experimental", "primary_observational", "primary_qualitative", "primary_theoretical",
    "primary_methodological", "study_methods", "study_limitation", "background_literature", "review_summary", "unclear",
]
CriticText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
RefList = Annotated[list[Identifier], Field(max_length=16)]


class CriticRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provenance_mode: Mode = "genuine"
    reevaluate_from: Identifier | None = None


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Identifier
    origin: Literal["original", "retrieved"]
    kind: Literal["trusted_claim", "source_context"]
    paper_id: Identifier
    chunk_id: Identifier
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1)
    claim_id: Identifier | None = None
    comparison_id: Identifier | None = None
    claim_text: str | None = None
    category: str | None = None
    paper_title: str | None = None
    surrounding_text: str | None = None
    source_fingerprint: str | None = None

    @model_validator(mode="after")
    def trusted_claim_has_source(self):
        if self.kind == "trusted_claim" and not all((self.claim_id, self.claim_text, self.category, self.source_fingerprint)):
            raise ValueError("A trusted evidence item requires a verified claim and source fingerprint.")
        if self.kind == "source_context" and (self.claim_id is not None or self.origin != "original"):
            raise ValueError("Source context is separately identified as original contextual evidence.")
        return self


class RetrievalConfig(BaseModel):
    version: str
    embedding_model: str
    embedding_dimensions: int
    vector_index: str
    candidate_multiplier: int
    max_queries: int
    top_k: int
    max_claims: int
    claims_per_paper: int
    timeout_seconds: int
    context_bytes: int


class RetrievalCoverage(BaseModel):
    status: RetrievalStatus
    scope: Literal["provenance_filtered_indexed_atlas_corpus"] = "provenance_filtered_indexed_atlas_corpus"
    corpus_freshness: Literal["snapshot_only"] = "snapshot_only"
    searched_at: datetime
    queries_planned: int = Field(ge=0)
    queries_completed: int = Field(ge=0)
    queries_at_limit: int = Field(ge=0)
    eligible_chunks: int = Field(ge=0)
    contextual_only_chunks: int = Field(ge=0)
    excluded_chunks: int = Field(ge=0)
    included_claims: int = Field(ge=0)
    limitations: list[Literal["query_failed", "retrieval_unavailable", "provenance_postfilter_at_limit",
                              "trusted_claim_page_limit", "unverified_retrieved_passages", "retrieved_source_changed",
                              "claim_limit", "critic_context_budget", "retrieval_deadline"]]


class CriticStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    basis: Literal["evidence", "logical_reasoning"]
    rationale: CriticText
    evidence_refs: RefList


class PremiseAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    premise_id: Identifier | None = Field(description="A supplied premise ID, or null for an additional premise.")
    premise: CriticText
    material: bool
    status: Literal["supported", "refuted", "unresolved"]
    rationale: CriticText
    evidence_refs: RefList


class EvidenceSufficiency(CriticStatement):
    status: Literal["sufficient", "inadequate", "uncertain"]


class NoveltyAssessment(CriticStatement):
    status: Literal["already_addressed", "partially_investigated", "no_relevant_counterevidence", "insufficient_information"]


class SignificanceAssessment(CriticStatement):
    status: Literal["meaningful_uncertainty", "limited", "unresolved"]


class MaterialObjection(CriticStatement):
    kind: Literal["contrary_evidence", "already_addressed", "scientific_scope_or_design", "missing_evidence"]


class EvidenceAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Identifier
    role: SourceRole


class CriticResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Verdict
    verdict_reason: CriticStatement
    evidence_sufficiency: EvidenceSufficiency
    novelty: NoveltyAssessment
    scientific_significance: SignificanceAssessment
    premises: list[PremiseAssessment] = Field(min_length=1, max_length=32)
    evidence_attribution: list[EvidenceAttribution] = Field(max_length=40)
    alternative_explanations: list[CriticStatement] = Field(max_length=8)
    feasibility_objections: list[CriticStatement] = Field(max_length=8)
    material_objections: list[MaterialObjection] = Field(max_length=8)
    unresolved_concerns: list[CriticStatement] = Field(max_length=8)
    recommended_revisions: list[CriticText] = Field(max_length=8)
    supporting_evidence_refs: RefList
    counterevidence_refs: RefList


class CriticAssessment(BaseModel):
    assessment_id: str
    gap_id: str
    provenance_mode: Mode
    discovery_pathway: DiscoveryPathway
    candidate_fingerprint: str
    assessment_fingerprint: str | None = None
    reevaluated_from: str | None = None
    status: ExecutionStatus
    current: bool = False
    failure_reason: str | None = None
    retry_after_seconds: int | None = Field(default=None, ge=0)
    result: CriticResult | None = None
    original_premises: dict[str, str]
    evidence: list[EvidenceItem] = Field(default_factory=list)
    retrieval_config: RetrievalConfig
    retrieval: RetrievalCoverage | None = None
    feasibility_status: FeasibilityStatus = "unavailable"
    feasibility_assessment_id: str | None = None
    model_name: str
    provider: str
    prompt_version: str
    created_at: datetime
    updated_at: datetime
    interpretation_status: Literal["unverified"] = "unverified"

    @model_validator(mode="after")
    def completed_result_is_auditable(self):
        if self.status == "completed" and (
            self.result is None or self.retrieval is None or not self.assessment_fingerprint or not self.evidence
        ):
            raise ValueError("A completed critique requires validated results, evidence, and coverage.")
        if self.status not in {"completed", "stale"} and self.result is not None:
            raise ValueError("An unfinished critique cannot carry a scientific verdict.")
        if self.current != (self.status == "completed"):
            raise ValueError("Only completed, fresh critiques are current.")
        return self


class CriticAssessmentList(BaseModel):
    items: list[CriticAssessment]
    limit: int
    next_after: str | None = None
