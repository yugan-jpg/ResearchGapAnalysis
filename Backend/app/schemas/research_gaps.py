"""Phase 7 requests and model output; generated interpretations require review."""
from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError
from typing import Annotated

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Mode = Literal["genuine", "synthetic"]
DiscoveryPathway = Literal["comparison", "limitation"]
GapDedupScope = Literal["all", "same_run", "other_runs"]
GapQuestionRelation = Literal["exact_duplicate", "potential_semantic_duplicate", "related", "distinct"]
MAX_LIMITATION_CLAIMS = 6


class GapCategory(str, Enum):
    empirical = "empirical"
    methodological = "methodological"
    theoretical = "theoretical"
    application = "application"


class ClaimReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: Identifier
    claim_id: Identifier


class GapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    discovery_pathway: DiscoveryPathway = "comparison"
    comparison_ids: list[Identifier] | None = Field(default=None, min_length=1, max_length=10)
    claim_refs: list[ClaimReference] | None = Field(default=None, min_length=1, max_length=MAX_LIMITATION_CLAIMS)
    provenance_mode: Mode = "genuine"

    @model_validator(mode="after")
    def evidence_matches_pathway(self):
        if self.discovery_pathway == "comparison":
            if not self.comparison_ids or "claim_refs" in self.model_fields_set:
                raise ValueError("The comparison pathway requires only comparison_ids.")
            if len(self.comparison_ids) != len(set(self.comparison_ids)):
                raise ValueError("Comparison IDs must be unique.")
        else:
            if not self.claim_refs or "comparison_ids" in self.model_fields_set:
                raise ValueError("The limitation pathway requires only claim_refs.")
            if len({ref.claim_id for ref in self.claim_refs}) != len(self.claim_refs):
                raise ValueError("Claim IDs must be unique.")
        return self


class Assertion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: ShortText
    evidence_refs: list[Identifier] = Field(min_length=1, max_length=12, description="One or more supplied reference IDs.")


class ProposedGap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: ShortText
    description: ShortText
    primary_category: GapCategory
    additional_categories: list[GapCategory] = Field(max_length=3, description="Distinct categories excluding the primary category.")
    research_question: ShortText
    unresolved_question: ShortText
    basis: Literal["direct_contradiction", "documented_limitation", "supported_mismatch"]
    assertions: list[Assertion] = Field(min_length=1, max_length=8, description="One or more cited assertions.")
    supporting_refs: list[Identifier] = Field(min_length=2, max_length=12, description="Two or more references from distinct papers.")
    qualifying_refs: list[Identifier] = Field(max_length=12)
    scope_limitations: list[ShortText] = Field(min_length=1, max_length=8, description="One or more scope limitations.")

    @model_validator(mode="after")
    def categories_unique(self):
        if self.primary_category in self.additional_categories or len(set(self.additional_categories)) != len(self.additional_categories):
            raise PydanticCustomError("comparison_categories_not_unique", "Additional categories must be distinct and exclude the primary category.")
        return self


class ProposedGaps(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[ProposedGap] = Field(max_length=10)


class LimitationAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anchor_refs: list[Identifier] = Field(min_length=1, max_length=MAX_LIMITATION_CLAIMS)
    affected_inference: ShortText
    observable_outcome: ShortText
    why_unresolved: ShortText
    unsupported_assumptions: list[ShortText] = Field(max_length=8)


class ProposedLimitationGap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_category: GapCategory
    additional_categories: list[GapCategory] = Field(max_length=3)
    research_question: ShortText
    limitation_analysis: LimitationAnalysis
    supporting_refs: list[Identifier] = Field(max_length=MAX_LIMITATION_CLAIMS)
    qualifying_refs: list[Identifier] = Field(max_length=12)
    scope_limitations: list[ShortText] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def categories_unique(self):
        if self.primary_category in self.additional_categories or len(set(self.additional_categories)) != len(self.additional_categories):
            raise ValueError("Gap categories must be distinct.")
        return self


class ProposedLimitationGaps(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[ProposedLimitationGap] = Field(max_length=10)


class EvidenceCitation(BaseModel):
    reference: str
    comparison_id: str
    paper_id: str
    claim_id: str
    chunk_id: str
    page_number: int
    quote: str


class LimitationSourceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Identifier
    paper_id: Identifier
    chunk_id: Identifier
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1)


class TrustedClaimCitation(LimitationSourceCitation):
    evidence_type: Literal["trusted_claim"]
    claim_id: Identifier


class ContextualPassageCitation(LimitationSourceCitation):
    evidence_type: Literal["source_context"]


class RecordedAssertion(Assertion):
    # Limitation assertions may copy a complete trusted quote, not only the
    # shorter assertion text allowed in model output.
    text: str = Field(min_length=1, max_length=6000)


class GapRecord(BaseModel):
    gap_id: str
    title: str
    description: str
    primary_category: GapCategory
    additional_categories: list[GapCategory]
    research_question: str
    unresolved_question: str
    basis: str
    assertions: list[RecordedAssertion]
    supporting_refs: list[str]
    qualifying_refs: list[str]
    scope_limitations: list[str]
    evidence: list[EvidenceCitation | TrustedClaimCitation | ContextualPassageCitation]
    comparison_ids: list[str]
    claim_ids: list[str]
    paper_ids: list[str]
    mismatch_types: list[str]
    provenance_mode: Mode
    evidence_fingerprint: str
    generation_key: str
    model_name: str
    prompt_version: str
    status: Literal["candidate"]
    interpretation_status: Literal["unverified"]
    novelty_statement: str
    created_at: datetime
    updated_at: datetime
    current: bool = True
    discovery_pathway: DiscoveryPathway = "comparison"
    limitation_analysis: LimitationAnalysis | None = None
    claim_refs: list[ClaimReference] | None = None

    @model_validator(mode="after")
    def evidence_matches_pathway(self):
        if self.discovery_pathway == "comparison":
            if (self.limitation_analysis is not None or self.claim_refs is not None
                    or any(not isinstance(c, EvidenceCitation) for c in self.evidence)):
                raise ValueError("A comparison candidate requires comparison citations.")
            if any(len(assertion.text) > 2000 for assertion in self.assertions):
                raise ValueError("A comparison assertion must not exceed 2000 characters.")
        elif (self.comparison_ids or self.mismatch_types or self.basis != "documented_limitation"
              or not self.claim_refs or self.limitation_analysis is None
              or any(isinstance(c, EvidenceCitation) for c in self.evidence)):
            raise ValueError("A limitation candidate requires a limitation analysis and claim or context citations.")
        return self

    def identity_payload(self, *, exclude: set[str]) -> dict:
        # Existing comparison hashes were computed before these fields existed.
        if self.discovery_pathway == "comparison":
            exclude = exclude | {"discovery_pathway", "limitation_analysis", "claim_refs"}
        return self.model_dump(mode="json", exclude=exclude)


class GapGenerateResponse(BaseModel):
    candidates: list[GapRecord]
    reused: bool
    message: str
    outcome: Literal["candidates_generated", "model_returned_empty", "reused_candidates", "reused_empty"]
    discovery_pathway: DiscoveryPathway = "comparison"


class GapList(BaseModel):
    items: list[GapRecord]
    skip: int
    limit: int


class GapDedupMatch(BaseModel):
    gap_id: str
    research_question: str
    same_generation_run: bool
    relation: GapQuestionRelation
    cosine_similarity: float = Field(ge=-1, le=1)


class GapDeduplication(BaseModel):
    gap_id: str
    provenance_mode: Mode
    embedding_model_name: str
    related_threshold: float
    potential_threshold: float
    matches: list[GapDedupMatch]
    skipped_unavailable: int
    next_after: str | None


class Dimension(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["evidence_supported", "assumption", "unknown"]
    reasoning: ShortText
    evidence_refs: list[Identifier] = Field(max_length=12)

    @model_validator(mode="after")
    def evidence_needed(self):
        if self.status == "evidence_supported" and not self.evidence_refs:
            raise PydanticCustomError("feasibility_citation_required", "Evidence-supported observations require source references.")
        return self


class Dimensions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_availability: Dimension
    methodology: Dimension
    technical_requirements: Dimension
    resources: Dimension
    research_scope: Dimension
    ethics: Dimension
    practical_constraints: Dimension


class ProposedFeasibility(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimensions: Dimensions
    suggested_methodology: ShortText
    datasets: list[ShortText] = Field(min_length=1, max_length=8)
    technical_resources: list[ShortText] = Field(min_length=1, max_length=8)
    obstacles: list[ShortText] = Field(min_length=1, max_length=8)
    ethical_considerations: list[ShortText] = Field(min_length=1, max_length=8)
    unknown_requirements: list[ShortText] = Field(max_length=12)
    classification: Literal["feasible", "conditionally_feasible", "low_feasibility", "insufficient_information"]
    reasoning: ShortText

    @model_validator(mode="after")
    def unknowns_are_not_assumed_satisfied(self):
        if self.classification == "feasible" and (self.unknown_requirements or any(
            dimension.status != "evidence_supported" for dimension in self.dimensions.__dict__.values()
        )):
            raise PydanticCustomError("feasibility_unverified_requirements", "Unverified requirements require a cautious classification.")
        if any(d.status == "unknown" for d in self.dimensions.__dict__.values()) and not self.unknown_requirements:
            raise PydanticCustomError("feasibility_unknowns_required", "Unknown requirements must be disclosed.")
        return self


class OperationalDimension(Dimension):
    status: Literal["assumption", "unknown"]


class FeasibilityDimensions(Dimensions):
    data_availability: OperationalDimension
    technical_requirements: OperationalDimension
    resources: OperationalDimension
    ethics: OperationalDimension


class FeasibilityModelOutput(ProposedFeasibility):
    """Constrain new responses without changing the schema used to read saved assessments."""

    dimensions: FeasibilityDimensions
    unknown_requirements: list[ShortText] = Field(min_length=1, max_length=12)
    classification: Literal["conditionally_feasible", "low_feasibility", "insufficient_information"]


class FeasibilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provenance_mode: Mode = "genuine"


class Assessment(BaseModel):
    assessment_id: str
    gap_id: str
    provenance_mode: Mode
    status: Literal["processing", "completed", "failed"]
    result: ProposedFeasibility | None = None
    failure_reason: str | None = None
    result_fingerprint: str | None = None
    candidate_fingerprint: str
    model_name: str
    prompt_version: str
    created_at: datetime
    updated_at: datetime
    current: bool = True
    interpretation_status: Literal["unverified"] = "unverified"


class AssessmentList(BaseModel):
    items: list[Assessment]
    skip: int
    limit: int
