"""Explainable, advisory ranking of current research-gap candidates."""

from typing import Literal

from pydantic import BaseModel, Field

RankingFactorName = Literal[
    "scientific_significance", "evidence_strength", "methodological_relevance",
    "corpus_novelty", "feasibility", "critic",
]
RankingFactorState = Literal["assessed", "uncertain", "missing", "unavailable"]
RankingCitationSource = Literal["gap", "critic"]


class RankingFactor(BaseModel):
    name: RankingFactorName
    weight: int = Field(ge=1, le=100)
    state: RankingFactorState
    value: float | None = Field(ge=0, le=1)
    score_adjustment: float
    reason: str
    citation_source: RankingCitationSource | None = None
    evidence_refs: list[str] = Field(default_factory=list)


class RankedGap(BaseModel):
    gap_id: str
    rank: int = Field(ge=1)
    score: float = Field(ge=0, le=100)
    assessed_weight: int = Field(ge=0, le=100)
    factors: list[RankingFactor]
    feasibility_assessment_id: str | None = None
    critic_assessment_id: str | None = None
    warnings: list[str]
    interpretation_status: Literal["unverified"] = "unverified"
