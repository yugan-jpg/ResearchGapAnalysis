"""Rank fresh evidence-linked candidates without additional provider calls."""

from collections.abc import Iterable, Mapping

from app.modules.feasibility_checker.service import candidate_fingerprint
from app.schemas.devils_advocate import CriticAssessment, CriticReviewResult
from app.schemas.ranking import RankedGap, RankingFactor
from app.schemas.research_gaps import Assessment, EvidenceCitation, GapRecord, Mode, TrustedClaimCitation


BASE_SCORE = 50
WEIGHTS = {
    "scientific_significance": 20,
    "evidence_strength": 25,
    "methodological_relevance": 15,
    "corpus_novelty": 10,
    "feasibility": 10,
    "critic": 20,
}
_ADVISORY_WARNING = "Advisory priority within the available evidence. Scientific validity and feasibility remain unverified."


def _factor(name, reason, *, value=None, state="uncertain", refs=(), citation_source=None):
    weight = WEIGHTS[name]
    return RankingFactor(
        name=name, weight=weight, state="assessed" if value is not None else state, value=value,
        score_adjustment=round(weight * (value - 0.5), 2) if value is not None else 0,
        reason=reason, evidence_refs=list(refs), citation_source=citation_source if refs else None,
    )


def _assessment_state(gap, fingerprint, assessment):
    if assessment is None:
        return "missing"
    if (assessment.current and assessment.status == "completed" and assessment.result is not None
            and assessment.gap_id == gap.gap_id and assessment.provenance_mode == gap.provenance_mode
            and assessment.candidate_fingerprint == fingerprint):
        return "assessed"
    return "unavailable"


def _trusted_evidence(gap):
    return {citation.reference: citation for citation in gap.evidence
            if isinstance(citation, (EvidenceCitation, TrustedClaimCitation)) and citation.quote.strip()}


def _known_refs(refs, evidence):
    return list(dict.fromkeys(ref for ref in refs if ref in evidence))


def _evidence_factor(gap, evidence):
    refs = _known_refs(gap.supporting_refs, evidence)
    count = len({(evidence[ref].paper_id, evidence[ref].claim_id) for ref in refs})
    if not count:
        return _factor("evidence_strength", "No eligible trusted supporting claim was available in the candidate evidence.")
    return _factor(
        "evidence_strength", f"{count} distinct trusted supporting claim(s) with source quotations. "
        "Claim count indicates evidence depth within the candidate.",
        value=(0.55, 0.70, 0.85)[min(count, 3) - 1], refs=refs, citation_source="gap",
    )


def _method_factor(gap, evidence, feasibility):
    if feasibility is not None:
        dimension = feasibility.dimensions.methodology
        refs = _known_refs(dimension.evidence_refs, evidence)
        if dimension.status == "evidence_supported" and refs:
            return _factor("methodological_relevance", "The preliminary methodology has trusted source support.",
                           value=0.85, refs=refs, citation_source="gap")
    if gap.limitation_analysis and gap.limitation_analysis.observable_outcome.strip():
        refs = _known_refs(gap.limitation_analysis.anchor_refs, evidence)
        if refs:
            return _factor("methodological_relevance", "The candidate specifies an observable outcome tied to a documented limitation.",
                           value=0.65, refs=refs, citation_source="gap")
    return _factor("methodological_relevance", "A method linked to the available evidence is still unverified.")


def _feasibility_factor(result, state):
    name = "feasibility"
    if result is None:
        reason = "No feasibility assessment is available." if state == "missing" else "The feasibility assessment did not complete or is stale."
        return _factor(name, reason, state=state)
    classification = result.classification
    if classification == "insufficient_information":
        return _factor(name, "The preliminary assessment found insufficient feasibility information.")
    value, reason = {
        "feasible": (0.75, "The available feasibility assessment was favorable. Practical requirements still need review."),
        "conditionally_feasible": (0.65, "The proposal may be feasible if the assessed conditions can be verified."),
        "low_feasibility": (0.15, "The preliminary assessment identified substantive practical barriers."),
    }[classification]
    return _factor(name, reason, value=value)


def _critic_factors(assessment, state):
    if state != "assessed":
        reason = ("No critic assessment is available." if state == "missing"
                  else "The critic did not return a current validated assessment.")
        return [_factor(name, reason, state=state) for name in ("scientific_significance", "corpus_novelty", "critic")]

    result = assessment.result
    evidence = {item.reference for item in assessment.evidence if item.kind == "trusted_claim"}
    if isinstance(result, CriticReviewResult):
        value, reason = {
            "supported": (0.65, "The reviewer recommends exploring the question."),
            "requires_revision": (0.35, "The reviewer recommends revising the question."),
            "insufficient_evidence": (None, "The reviewer found too little evidence for a recommendation."),
        }[result.verdict]
        if assessment.debate is not None:
            reason = ("Final advisory recommendation after rebuttal. " if assessment.debate.status == "completed"
                      else "Initial review used because the rebuttal is incomplete. ") + reason
        return [
            _factor("scientific_significance", "Scientific significance has no separate assessment."),
            _factor("corpus_novelty", "Novelty remains unverified in the indexed evidence."),
            _factor("critic", reason, value=value, refs=_known_refs(result.verdict_reason.evidence_refs, evidence),
                    citation_source="critic"),
        ]
    significance = result.scientific_significance
    value, reason = {
        "meaningful_uncertainty": (0.85, "The critic identified meaningful scientific uncertainty."),
        "limited": (0.20, "The critic found that addressing the question would have limited scientific significance."),
        "unresolved": (None, "The critic could not establish scientific significance."),
    }[significance.status]
    significance_factor = _factor(
        "scientific_significance", reason, value=value,
        refs=_known_refs(significance.evidence_refs, evidence), citation_source="critic",
    )

    novelty = result.novelty
    novelty_refs = _known_refs(novelty.evidence_refs, evidence)
    if novelty.status == "already_addressed" and novelty_refs:
        novelty_factor = _factor("corpus_novelty", "The critic cited prior work addressing the same question.",
                                 value=0.10, refs=novelty_refs, citation_source="critic")
    elif novelty.status == "partially_investigated" and novelty_refs:
        novelty_factor = _factor("corpus_novelty", "Prior work overlaps part of the question.",
                                 value=0.50, refs=novelty_refs, citation_source="critic")
    elif (novelty.status == "no_relevant_counterevidence" and assessment.retrieval is not None
          and assessment.retrieval.status == "complete" and assessment.retrieval.included_claims > 0
          and not assessment.retrieval.limitations):
        novelty_factor = _factor("corpus_novelty", "The completed search found no directly relevant prior work in the available corpus.",
                                 value=0.65)
    else:
        novelty_factor = _factor("corpus_novelty", "Available evidence and search coverage leave corpus novelty unresolved.")

    value, reason = {
        "supported": (0.85, "The critic supported the scoped gap within the available evidence."),
        "requires_revision": (0.35, "The critic identified a material issue requiring revision."),
        "insufficient_evidence": (None, "The critic completed its assessment and abstained because evidence was insufficient."),
        "rejected": (0.05, "The critic rejected the scoped gap based on a decisive objection."),
    }[result.verdict]
    verdict_factor = _factor(
        "critic", reason, value=value, refs=_known_refs(result.verdict_reason.evidence_refs, evidence),
        citation_source="critic",
    )
    return [significance_factor, novelty_factor, verdict_factor]


def rank_gaps(
    gaps: Iterable[GapRecord], *, provenance_mode: Mode = "genuine",
    feasibility: Mapping[str, Assessment] | None = None, critics: Mapping[str, CriticAssessment] | None = None,
) -> list[RankedGap]:
    """Rank hydrated candidates from one provenance scope using only current stage results."""
    feasibility = feasibility or {}
    critics = critics or {}
    current_gaps = {gap.gap_id: gap for gap in gaps if gap.current and gap.provenance_mode == provenance_mode}
    ranked = []
    for gap in current_gaps.values():
        fingerprint = candidate_fingerprint(gap)
        preliminary, critic = feasibility.get(gap.gap_id), critics.get(gap.gap_id)
        feasibility_state = _assessment_state(gap, fingerprint, preliminary)
        critic_state = _assessment_state(gap, fingerprint, critic)
        proposal = preliminary.result if feasibility_state == "assessed" else None
        evidence = _trusted_evidence(gap)
        significance, novelty, verdict = _critic_factors(critic, critic_state)
        factors = [
            significance, _evidence_factor(gap, evidence), _method_factor(gap, evidence, proposal),
            novelty, _feasibility_factor(proposal, feasibility_state), verdict,
        ]
        warnings = [_ADVISORY_WARNING]
        if any(factor.value is None for factor in factors):
            warnings.append("Unresolved and unavailable factors leave the baseline unchanged.")
        if critic_state == "assessed" and critic.retrieval.status != "complete":
            warnings.append("Critic coverage was incomplete or empty.")
        ranked.append(RankedGap(
            rank=1, gap_id=gap.gap_id, score=round(BASE_SCORE + sum(f.score_adjustment for f in factors), 2),
            assessed_weight=sum(f.weight for f in factors if f.state == "assessed"),
            feasibility_assessment_id=preliminary.assessment_id if feasibility_state == "assessed" else None,
            critic_assessment_id=critic.assessment_id if critic_state == "assessed" else None,
            factors=factors, warnings=warnings,
        ))
    ranked.sort(key=lambda item: (-item.score, -item.assessed_weight, item.gap_id))
    return [item.model_copy(update={"rank": index}) for index, item in enumerate(ranked, 1)]
