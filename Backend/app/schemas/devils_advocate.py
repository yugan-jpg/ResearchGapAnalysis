"""Phase 8 request, evidence, scientific output, and assessment contracts."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StringConstraints, model_serializer, model_validator

from app.schemas.research_gaps import DiscoveryPathway, Identifier, Mode

Verdict = Literal["supported", "requires_revision", "insufficient_evidence", "rejected"]
ExecutionStatus = Literal["processing", "completed", "incomplete", "unavailable", "failed", "stale"]
RetrievalStatus = Literal["complete", "empty", "incomplete", "failed"]
RetrievalExecution = Literal["not_started", "completed", "partial", "failed"]
EmbeddingReadiness = Literal["cold", "loading", "ready", "failed", "unknown"]
RetrievalStage = Literal["initialization", "index_validation", "encoding", "atlas_search", "trusted_claim_selection",
                         "claim_ranking", "context_assembly"]
NoveltyStatus = Literal["already_addressed", "partially_investigated", "no_relevant_counterevidence", "insufficient_information"]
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
    debate: StrictBool = False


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
    embedding_readiness_timeout_seconds: int | None = Field(default=None, ge=1, le=300)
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
                              "claim_limit", "critic_context_budget", "critic_token_budget", "retrieval_deadline",
                              "embedding_initialization_unavailable",
                              "index_validation_failed", "embedding_encoding_failed", "claim_selection_failed"]]
    execution: RetrievalExecution | None = None
    queries_attempted: int | None = Field(default=None, ge=0)
    claims_considered: int | None = Field(default=None, ge=0)
    claims_selected: int | None = Field(default=None, ge=0)
    eligible_claims_by_paper: dict[str, int] = Field(default_factory=dict)
    selected_claims_by_paper: dict[str, int] = Field(default_factory=dict)
    omissions: dict[Literal["duplicate_claims", "retrieved_claim_limit", "retrieved_context_budget",
                            "retrieved_surrounding_budget",
                            "required_original_context_budget", "feasibility_context_budget",
                            "feasibility_detail_budget"], int] = Field(default_factory=dict)
    stage_ms: dict[RetrievalStage, int] = Field(default_factory=dict)
    failed_stage: RetrievalStage | None = None
    embedding_before: EmbeddingReadiness = "unknown"
    embedding_after: EmbeddingReadiness = "unknown"


class CriticStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    basis: Literal["evidence", "logical_reasoning"]
    rationale: CriticText
    evidence_refs: RefList


class PremiseAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    premise_id: Identifier | None = Field(description="A supplied premise ID, or null for an additional premise.")
    premise: str = Field(min_length=1)
    material: bool
    status: Literal["supported", "refuted", "unresolved"]
    rationale: CriticText
    evidence_refs: RefList


class EvidenceSufficiency(CriticStatement):
    status: Literal["sufficient", "inadequate", "uncertain"]


class NoveltyAssessment(CriticStatement):
    status: NoveltyStatus


class SignificanceAssessment(CriticStatement):
    status: Literal["meaningful_uncertainty", "limited", "unresolved"]


class MaterialObjection(CriticStatement):
    kind: Literal["contrary_evidence", "already_addressed", "scientific_scope_or_design", "missing_evidence"]


class EvidenceAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Identifier
    role: SourceRole


class CriticResult(BaseModel):
    """Historical scientific assessments."""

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
    supporting_evidence_refs: list[Identifier] = Field(max_length=40)
    counterevidence_refs: list[Identifier] = Field(max_length=40)


class ReviewNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: CriticText
    refs: RefList = Field(default_factory=list)


class CriticOutput(BaseModel):
    """Evidence-linked advisory review returned by the provider."""

    model_config = ConfigDict(extra="forbid")
    recommendation: Literal["worth_exploring", "revise", "insufficient_evidence"]
    summary: ReviewNote
    concerns: list[ReviewNote] = Field(min_length=1, max_length=6)
    improvements: list[CriticText] = Field(min_length=1, max_length=6)


class CriticReviewStatement(CriticStatement):
    basis: Literal["evidence", "contextual_evidence", "logical_reasoning"]
    context_refs: RefList = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        # Preserve the serialized form and fingerprint of reviews without contextual citations.
        if not self.context_refs:
            data.pop("context_refs", None)
        return data


class CriticReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["supported", "requires_revision", "insufficient_evidence"]
    verdict_reason: CriticReviewStatement
    concerns: list[CriticReviewStatement] = Field(min_length=1, max_length=6)
    recommended_revisions: list[CriticText] = Field(min_length=1, max_length=6)


class DesignMismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anchor: Identifier
    question_requirement: CriticText
    design_feature: CriticText
    consequence: CriticText


class ObjectionJudgment(MaterialObjection):
    premise_id: Identifier | None
    design_mismatch: DesignMismatch | None


class LinkedRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objection_index: StrictInt | None
    premise_id: Identifier | None
    action: CriticText
    intended_effect: CriticText


class EvidenceBlocker(BaseModel):
    model_config = ConfigDict(extra="forbid")
    premise_id: Identifier | None
    scope: CriticText
    blocker: CriticText
    needed_evidence: CriticText


class FeasibilityJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: Literal["methodology", "data_access", "resources", "ethics", "permissions"]
    grounding: Literal["unverified", "preliminary_assessment", "trusted_methodology"]
    rationale: CriticText | None
    evidence_refs: RefList


class CriticDesign(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anchor: Literal["research_question", "proposed_observation", "feasibility_method"]
    excerpt: CriticText
    requirement: CriticText


IssueKind = Literal["counterevidence", "prior_work", "design", "blocker", "alternative"]
IssueImpact = Literal["decisive", "repairable", "unresolved", "context"]


class _CriticIssueFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: IssueKind
    rationale: CriticText
    premise: Identifier | None = None
    scope: Literal["same_scope", "partially_overlapping"] | None = None
    action: CriticText | None = None
    design: CriticDesign | None = None


class CriticIssue(_CriticIssueFields):
    impact: IssueImpact
    refs: RefList


class CriticJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficiency: Literal["sufficient", "inadequate", "uncertain"]
    significance: Literal["meaningful_uncertainty", "limited", "unresolved"]
    rationale: CriticText
    reviewed_no_direct_match: StrictBool


class CriticMethodology(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: CriticText
    refs: RefList


class CriticContractDetails(BaseModel):
    version: Literal["critic-contract-v3"] = "critic-contract-v3"
    premise_source_refs: dict[str, list[str]]
    qualifier_refs: dict[str, list[str]]
    immaterial_reasons: dict[str, str]
    additional_premise_ids: list[str]
    novelty_scope: Literal["same_scope", "partially_overlapping"] | None
    material_objections: list[ObjectionJudgment]
    recommended_revisions: list[LinkedRevision]
    feasibility_objections: list[FeasibilityJudgment]
    abstention: EvidenceBlocker | None


CRITIC_CONTRACT_VERSION = "critic-contract-v4"
CRITIC_VERDICT_POLICY_VERSION = "critic-verdict-v1"


class CriticV4Details(BaseModel):
    version: Literal["critic-contract-v4"] = CRITIC_CONTRACT_VERSION
    verdict_policy_version: Literal["critic-verdict-v1"] = CRITIC_VERDICT_POLICY_VERSION
    premise_source_refs: dict[str, list[str]]
    qualifier_refs: dict[str, list[str]]
    publication_groups: list[list[Identifier]]
    issues: list[CriticIssue]
    judgment: CriticJudgment
    methodology: CriticMethodology | None = None


CRITIC_REVIEW_VERSION = "critic-review-v1"


class CriticReviewDetails(BaseModel):
    version: Literal["critic-review-v1"] = CRITIC_REVIEW_VERSION
    qualifier_refs: dict[str, list[str]]
    publication_groups: list[list[Identifier]]


CriticRule = Literal[
    "source_attribution", "source_role_conflict", "premise_coverage", "incomplete_novelty_search", "invalid_novelty_citations",
    "invalid_evidence_reference", "objection_basis", "uncited_premise_verdict", "unlisted_refutation",
    "novelty_without_primary_evidence", "unsupported_positive_verdict", "revision_without_action",
    "rejection_without_objection", "novelty_scope", "objection_link", "design_mismatch", "abstention_blocker",
    "abstention_conflict", "feasibility_grounding", "duplicate_json_key",
    "premise_materiality", "issue_impact", "primary_refutation", "judgment_conflict", "verdict_policy",
]
CriticStructuralFailure = Literal["duplicate_key", "invalid_json", "missing", "extra", "enum", "type", "bounds",
                                 "provider_schema", "provider_envelope", "truncated"]
MAX_CRITIC_VIOLATIONS = 12
MAX_DIAGNOSTIC_ALIASES = 4
DIAGNOSTIC_ALIAS_PATTERN = r"(?:[Cc][1-9][0-9]?[LRlr]|[LlRrSsXxDdPp][1-9][0-9]?)"


class CriticUnexpectedAlias(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alias: Annotated[str, StringConstraints(max_length=4, pattern=f"^{DIAGNOSTIC_ALIAS_PATTERN}$")]
    kind: Literal["qualifier_passage", "shared_excerpt", "paper_alias", "premise_id", "case_variant", "unissued_alias"]
    position: int = Field(ge=0, lt=40)


class CriticViolation(BaseModel):
    rule: CriticRule
    field: str
    issue_kind: IssueKind | None = None
    missing_aliases: list[str] = Field(default_factory=list, max_length=40)
    unexpected_reference_count: int | None = None
    unexpected_aliases: list[CriticUnexpectedAlias] = Field(default_factory=list, max_length=MAX_DIAGNOSTIC_ALIASES)
    unreported_reference_count: int | None = Field(default=None, ge=0)
    duplicate_positions: list[int] = Field(default_factory=list, max_length=16)
    missing_premise_ids: list[str] = Field(default_factory=list, max_length=32)
    duplicate_premise_ids: list[str] = Field(default_factory=list, max_length=32)
    expected: list[str] = Field(default_factory=list, max_length=8)
    actual: str | None = None


class CriticAttempt(BaseModel):
    input_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    estimated_input_tokens: int
    reserved_completion_tokens: int
    provider_tokens_remaining: int | None = None
    cumulative_provider_model_tokens: int | None = None


class CriticDiagnostics(BaseModel):
    failed_stage: Literal["provider_configuration", "retrieval", "context_assembly", "dependency_validation",
                          "provider_request", "response_validation", "persistence"] | None = None
    validation_rule: str | None = None
    output_field: str | None = None
    response_format: Literal["json_schema", "json_object"] | None = None
    structural_failure: CriticStructuralFailure | None = None
    rate_limit_origin: Literal["local_preflight", "provider_429"] | None = None
    token_headroom: int | None = None
    attempts: list[CriticAttempt] = Field(default_factory=list)
    violations: list[CriticViolation] = Field(default_factory=list, max_length=MAX_CRITIC_VIOLATIONS)
    violation_count: int = 0
    violations_truncated: bool = False


class CriticDebate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["completed", "incomplete"]
    model_name: str
    provider: str
    reasoning_effort: Literal["low", "medium", "high"]
    # Completed debates put the final rebuttal in the assessment result. Incomplete debates keep Qwen there.
    initial_review: CriticReviewResult | None = None
    failure_reason: str | None = None
    omitted_retrieved_claims: int = Field(default=0, ge=0)
    estimated_input_tokens: int | None = Field(default=None, ge=0)
    reserved_completion_tokens: int = Field(ge=1)
    diagnostics: CriticDiagnostics = Field(default_factory=CriticDiagnostics)

    @model_validator(mode="after")
    def keeps_the_initial_review(self):
        if self.status == "completed":
            if self.initial_review is None or self.failure_reason is not None:
                raise ValueError("A completed debate keeps the initial review.")
        elif self.initial_review is not None or not self.failure_reason:
            raise ValueError("An incomplete debate keeps the initial review as the assessment result.")
        return self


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
    result: CriticReviewResult | CriticResult | None = None
    debate: CriticDebate | None = None
    contract_details: CriticReviewDetails | CriticContractDetails | CriticV4Details | None = None
    original_premises: dict[str, str]
    evidence: list[EvidenceItem] = Field(default_factory=list)
    retrieval_config: RetrievalConfig
    retrieval: RetrievalCoverage | None = None
    feasibility_status: FeasibilityStatus = "unavailable"
    feasibility_assessment_id: str | None = None
    feasibility_result_fingerprint: str | None = None
    diagnostics: CriticDiagnostics | None = None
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
        if self.debate is not None and not isinstance(self.result, CriticReviewResult):
            raise ValueError("A debate requires an advisory review result.")
        if self.current != (self.status == "completed"):
            raise ValueError("Only completed, fresh critiques are current.")
        return self


class CriticAssessmentList(BaseModel):
    items: list[CriticAssessment]
    limit: int
    next_after: str | None = None
