"""Exercise ranking against real stage contracts and isolated storage."""

import pytest

from app.modules.devils_advocate.service import CriticService
from app.modules.feasibility_checker.service import FeasibilityService
from app.modules.research_gap_analysis.service import GapService
from app.modules.research_gap_ranking.service import BASE_SCORE, rank_gaps
from app.schemas.research_gaps import ClaimReference
from test_devils_advocate import CriticClient, comparison_gap, historical_result, response_for, retrieved_study, setup
from test_research_gaps import (
    FakeClient, SAMPLING_CLAIMS, feasibility, generate_limitation, insert_trusted_study, limitation_proposal,
)


def _rank(gap, *, preliminary=None, critic=None):
    return rank_gaps([gap], feasibility={gap.gap_id: preliminary}, critics={gap.gap_id: critic})[0]


def _factors(row):
    return {factor.name: factor for factor in row.factors}


def test_critic_execution_failure_stays_neutral_while_valid_verdicts_adjust_score(setup):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    gap = GapService(db, settings).get(gap.gap_id, "genuine")
    retrieved_study(db, search)
    positive, _ = CriticService(db, settings, CriticClient(), search).assess(gap.gap_id, "genuine")
    negative_client = CriticClient(lambda payload: response_for(payload, "requires_revision"))
    negative, _ = CriticService(db, settings, negative_client, search).assess(
        gap.gap_id, "genuine", reevaluate_from=positive.assessment_id,
    )
    failed = positive.model_copy(update={"status": "failed", "current": False, "result": None})
    missing_row, failed_row = _rank(gap), _rank(gap, critic=failed)
    positive_row, negative_row = _rank(gap, critic=positive), _rank(gap, critic=negative)
    assert positive_row.score > missing_row.score == failed_row.score > negative_row.score
    assert _factors(missing_row)["critic"].state == "missing"
    assert _factors(failed_row)["critic"].state == "unavailable"
    assert _factors(failed_row)["critic"].score_adjustment == 0
    assert _factors(negative_row)["critic"].score_adjustment < 0
    for row in (positive_row, negative_row):
        assert _factors(row)["scientific_significance"].value is None
        assert _factors(row)["corpus_novelty"].value is None
    assert positive_row.interpretation_status == "unverified"
    assert negative_row.critic_assessment_id == negative.assessment_id

    critic_factor = _factors(negative_row)["critic"]
    assert critic_factor.citation_source == "critic" and critic_factor.evidence_refs
    cited = {item.reference: item for item in negative.evidence}
    for ref in critic_factor.evidence_refs:
        evidence = cited[ref]
        chunk = db.paper_chunks.find_one({"chunk_id": evidence.chunk_id, "paper_id": evidence.paper_id})
        assert chunk["page_number"] == evidence.page_number and evidence.quote in chunk["text"]
    legacy = positive.model_copy(update={"result": historical_result(positive)})
    historic_factors = _factors(_rank(gap, critic=legacy))
    assert historic_factors["scientific_significance"].value == 0.85
    assert historic_factors["corpus_novelty"].value == 0.50


def test_feasibility_barriers_differ_from_missing_and_stale_assessments(setup):
    db, settings, _ = setup
    gap = comparison_gap(db, settings)
    gap = GapService(db, settings).get(gap.gap_id, "genuine")
    low, _ = FeasibilityService(db, settings, FakeClient(feasibility("low_feasibility"))).assess(gap.gap_id, "genuine")
    unavailable = low.model_copy(update={"candidate_fingerprint": "different-candidate-fingerprint"})
    missing_row, low_row, stale_row = _rank(gap), _rank(gap, preliminary=low), _rank(gap, preliminary=unavailable)
    assert missing_row.score == stale_row.score > low_row.score
    assert _factors(low_row)["feasibility"].state == "assessed"
    assert _factors(stale_row)["feasibility"].state == "unavailable"
    assert low_row.feasibility_assessment_id == low.assessment_id and stale_row.feasibility_assessment_id is None
    assert low_row.score == pytest.approx(BASE_SCORE + sum(factor.score_adjustment for factor in low_row.factors))
    assert low_row.assessed_weight == sum(factor.weight for factor in low_row.factors if factor.value is not None)


def test_scientific_abstention_and_incomplete_coverage_leave_novelty_unscored(setup):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    gap = GapService(db, settings).get(gap.gap_id, "genuine")
    retrieved_study(db, search)
    search.failures.add(0)
    client = CriticClient(lambda payload: response_for(payload, "insufficient_evidence"))
    assessment, _ = CriticService(db, settings, client, search).assess(gap.gap_id, "genuine")
    row = _rank(gap, critic=assessment)
    factors = _factors(row)
    assert assessment.current and assessment.retrieval.status == "incomplete"
    assert factors["corpus_novelty"].state == factors["critic"].state == "uncertain"
    assert factors["corpus_novelty"].value is None and factors["critic"].value is None
    assert row.critic_assessment_id == assessment.assessment_id


def test_ranking_links_trusted_claims_and_keeps_qualifiers_out_of_support(setup):
    db, settings, _ = setup
    insert_trusted_study(db, "study", "chunk-study", SAMPLING_CLAIMS,
                         context="The authors cannot exclude biases due to this heterogeneity.")
    refs = [ClaimReference(paper_id="study", claim_id=claim_id) for claim_id, _, _ in SAMPLING_CLAIMS]
    service = GapService(db, settings, FakeClient({"candidates": [limitation_proposal()]}))
    gap = generate_limitation(service, refs)[0][0]
    gap = gap.model_copy(update={"supporting_refs": [*gap.supporting_refs, *gap.qualifying_refs]})
    factors = _factors(_rank(gap))
    assert factors["evidence_strength"].citation_source == "gap"
    assert set(factors["evidence_strength"].evidence_refs) == {"L1", "L2", "L3"}
    assert factors["methodological_relevance"].evidence_refs == ["L1"]
    assert any(item.reference == "S1" and item.evidence_type == "source_context" for item in gap.evidence)


def test_ties_are_stable_and_only_current_selected_provenance_is_ranked(setup):
    db, settings, _ = setup
    gap = comparison_gap(db, settings)
    first, second = [gap.model_copy(update={"gap_id": identifier}) for identifier in ("a", "b")]
    stale = gap.model_copy(update={"gap_id": "stale", "current": False})
    synthetic = gap.model_copy(update={"gap_id": "synthetic", "provenance_mode": "synthetic"})
    candidates = [second, stale, synthetic, first]
    rows = rank_gaps(candidates)
    assert [(row.rank, row.gap_id) for row in rows] == [(1, "a"), (2, "b")]
    assert rows == rank_gaps(reversed(candidates))
    assert [row.gap_id for row in rank_gaps(candidates, provenance_mode="synthetic")] == ["synthetic"]
