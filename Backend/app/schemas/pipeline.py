"""Public progress and evidence contracts for bounded Phase 9 runs."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, field_validator

from app.schemas.devils_advocate import CriticAssessment
from app.schemas.ranking import RankedGap
from app.schemas.research_gaps import Assessment, GapRecord, Identifier, Mode


StageName = Literal[
    "ingestion", "embeddings", "claim_extraction", "structural_similarity", "contradiction_detection",
    "gap_generation", "feasibility", "devils_advocate", "ranking",
]
STAGES: tuple[StageName, ...] = (
    "ingestion", "embeddings", "claim_extraction", "structural_similarity", "contradiction_detection",
    "gap_generation", "feasibility", "devils_advocate", "ranking",
)
RunStatus = Literal["queued", "running", "awaiting_provenance", "paused", "completed", "partial", "failed"]
UnitStatus = Literal["completed", "partial", "failed", "skipped", "empty", "deferred"]


class AnalysisOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)] | None = None
    provenance_mode: Mode = "genuine"
    max_chunks_per_paper: int = Field(default=2, ge=1, le=4)
    max_comparisons: int = Field(default=2, ge=1, le=4)
    max_assessments: int = Field(default=3, ge=1, le=5)
    include_critic: bool = True


class AnalysisStart(AnalysisOptions):
    paper_ids: list[Identifier] = Field(min_length=1, max_length=3)

    @field_validator("paper_ids")
    @classmethod
    def distinct_papers(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Choose distinct paper IDs.")
        return value


class AnalysisUnit(BaseModel):
    key: str
    status: UnitStatus
    reason: str | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)
    retry_after_seconds: int | None = Field(default=None, ge=0)


class AnalysisStage(BaseModel):
    stage: StageName
    status: Literal["pending", "running", "completed", "partial", "failed", "skipped", "empty", "deferred"] = "pending"
    units: list[AnalysisUnit] = Field(default_factory=list)


class AnalysisProgress(BaseModel):
    run_id: str
    request: AnalysisStart
    status: RunStatus
    active_stage: StageName | None = None
    stages: list[AnalysisStage]
    can_continue: bool
    reason: str | None = None
    retry_after_seconds: int | None = Field(default=None, ge=0)
    created_at: datetime
    updated_at: datetime


class AnalysisCandidate(BaseModel):
    gap: GapRecord
    ranking: RankedGap
    feasibility: Assessment | None = None
    feasibility_outcome: AnalysisUnit | None = None
    critic: CriticAssessment | None = None
    critic_outcome: AnalysisUnit | None = None


class AnalysisResults(BaseModel):
    run: AnalysisProgress
    candidates: list[AnalysisCandidate]
    warnings: list[str] = Field(default_factory=list)
    interpretation_status: Literal["unverified"] = "unverified"
