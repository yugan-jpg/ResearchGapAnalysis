"""Offline end-to-end coverage using real orchestration stage adapters."""

import mongomock
import pytest

from app.core.config import Settings
from app.db.indexes import initialize_database
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.devils_advocate.service import CriticService
from app.modules.feasibility_checker import service as feasibility_module
from app.modules.pipeline import stages as stage_module
from app.modules.pipeline.service import PipelineService
from app.modules.pipeline.stages import PipelineStages
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable
from app.modules.research_gap_analysis.service import GapService
from app.schemas.pipeline import AnalysisStart
from test_devils_advocate import CriticClient, Search, response_for
from test_research_gaps import FakeClient, SAMPLING_CLAIMS, add_comparison, feasibility, insert_trusted_study, limitation_proposal


@pytest.mark.parametrize("debate", [False, True])
def test_pipeline_real_adapters_generate_rank_and_reuse_trusted_limitation_gap(monkeypatch, debate):
    db = mongomock.MongoClient().phase9
    initialize_database(db)
    settings = Settings(_env_file=None, embedding_dimensions=2, llm_model_name="primary",
                        verifier_model_name="secondary", verifier_enabled=True, critic_pipeline_debate_enabled=debate)
    paper, chunk = "sampling-paper", "sampling-page"
    qualifier = "Although most results showed consistency across years, we cannot exclude biases due to this heterogeneity."
    insert_trusted_study(db, paper, chunk, SAMPLING_CLAIMS, context=qualifier)
    db.papers.update_one({"paper_id": paper}, {"$set": {"status": "processed", "total_chunks": 1}})
    embedder = Search(monkeypatch)
    embedder.model_name, embedder.dimensions = settings.embedding_model_name, settings.embedding_dimensions

    gap_client = FakeClient({"candidates": [limitation_proposal()]})
    feasibility_client = FakeClient(feasibility())
    critic_client = CriticClient(lambda payload: response_for(payload, "insufficient_evidence"))
    rebuttal_client = CriticClient(lambda payload: response_for(payload, "requires_revision"))
    monkeypatch.setattr(QwenClaimClient, "_request", lambda *args, **kwargs: pytest.fail("Unexpected provider request"))
    monkeypatch.setattr(feasibility_module, "QwenClaimClient", lambda settings: feasibility_client)
    monkeypatch.setattr(stage_module, "CriticService",
                        lambda db, settings, embedder: CriticService(
                            db, settings, client=critic_client, embedder=embedder, rebuttal_client=rebuttal_client))
    adapters = PipelineStages(db, settings, embedder)
    adapters.gaps = GapService(db, settings, gap_client)
    service = PipelineService(db, settings, adapters)

    run = service.create(AnalysisStart(paper_ids=[paper]))
    service.execute(run.run_id)
    results = service.results(run.run_id)
    assert results.run.status == "completed"
    extraction = next(stage for stage in results.run.stages if stage.stage == "claim_extraction")
    assert extraction.units[0].details["reused"]
    candidate, = results.candidates
    assert candidate.gap.current and candidate.gap.discovery_pathway == "limitation"
    assert any(qualifier in citation.quote for citation in candidate.gap.evidence)
    assert candidate.feasibility.current and candidate.critic.current
    assert candidate.critic.result.verdict == ("requires_revision" if debate else "insufficient_evidence")
    if debate:
        assert candidate.critic.debate.initial_review.verdict == "insufficient_evidence"
    assert candidate.ranking.gap_id == candidate.gap.gap_id

    second = service.create(AnalysisStart(paper_ids=[paper]))
    service.execute(second.run_id)
    rerun = service.results(second.run_id)
    assert rerun.run.status == "completed" and rerun.candidates[0].gap.gap_id == candidate.gap.gap_id
    assert gap_client.calls == feasibility_client.calls == len(critic_client.calls) == 1
    assert len(rebuttal_client.calls) == int(debate)

    db.paper_chunks.update_one({"chunk_id": chunk}, {"$set": {"text": "The source evidence changed."}})
    assert service.results(run.run_id).candidates == []


def test_discovery_reuses_only_current_comparisons_in_the_requested_provenance():
    db = mongomock.MongoClient().phase9_comparison
    initialize_database(db)
    settings = Settings(_env_file=None, llm_model_name="primary", verifier_model_name="secondary")
    comparison = add_comparison(db, settings, mode="synthetic")
    db.papers.update_many({}, {"$set": {"status": "processed"}})
    stages = PipelineStages(db, settings, embedder=object())

    with pytest.raises(EvidenceUnavailable, match="ineligible provenance"):
        stages.discover("paper-a", "paper-b", "genuine", 2)
    reused = stages.discover("paper-a", "paper-b", "synthetic", 2)
    assert reused.details["comparison_ids"] == [comparison] and reused.details["reused"]
    db.paper_chunks.update_one({"chunk_id": "chunk-a"}, {"$set": {"text": "The source evidence changed."}})
    expired = stages.discover("paper-a", "paper-b", "synthetic", 2)
    assert expired.status == "empty" and expired.details["comparison_ids"] == []
