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
from app.schemas.claims import LLMClaimPayload
from app.schemas.comparisons import Candidate, ClaimSource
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
    db.paper_chunks.update_one({"chunk_id": chunk}, {"$set": {"claim_extraction_status": "completed"}})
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


def test_discovery_reuses_only_current_comparisons_in_the_requested_provenance(monkeypatch):
    db = mongomock.MongoClient().phase9_comparison
    initialize_database(db)
    settings = Settings(_env_file=None, llm_model_name="primary", verifier_model_name="secondary")
    comparison = add_comparison(db, settings, mode="synthetic")
    db.papers.update_many({}, {"$set": {"status": "processed"}})
    stages = PipelineStages(db, settings, embedder=object())
    monkeypatch.setattr(stage_module.StructuralSimilarityService, "discover", lambda *args: ([], None, 1))

    with pytest.raises(EvidenceUnavailable, match="ineligible provenance"):
        stages.discover("paper-a", "paper-b", "genuine", 2)
    reused = stages.discover("paper-a", "paper-b", "synthetic", 2)
    assert reused.details["comparison_ids"] == [comparison] and reused.details["reused"]
    db.paper_chunks.update_one({"chunk_id": "chunk-a"}, {"$set": {"text": "The source evidence changed."}})
    expired = stages.discover("paper-a", "paper-b", "synthetic", 2)
    assert expired.status == "empty" and expired.details["comparison_ids"] == []


def test_existing_trusted_claims_do_not_skip_fresh_chunk_budget(monkeypatch):
    db = mongomock.MongoClient().phase9_extraction
    settings = Settings(_env_file=None, llm_model_name="primary", verifier_model_name="secondary", verifier_enabled=True)
    insert_trusted_study(db, "study", "source", SAMPLING_CLAIMS)
    db.papers.update_one({"paper_id": "study"}, {"$set": {"status": "processed", "total_chunks": 4}})
    db.paper_chunks.update_one({"chunk_id": "source"}, {"$set": {"claim_extraction_status": "completed"}})
    db.paper_chunks.insert_many({"paper_id": "study", "chunk_id": f"new-{index}", "chunk_index": index,
                                "page_number": index + 1, "text": "A narrative with no research claims."}
                               for index in range(1, 4))
    calls = []

    def extract(client, paper_id, chunk_id, page_number, chunk_text):
        calls.append(chunk_id)
        return LLMClaimPayload(claims=[])

    monkeypatch.setattr(QwenClaimClient, "extract_claims", extract)
    stages = PipelineStages(db, settings, embedder=object())
    first = stages.extract("study", "genuine", 1, 0)
    assert first.status == "partial" and first.details["processed_chunks"] == 1
    assert first.details["remaining_chunks"] == 2 and first.details["trusted_claim_sample_count"] == len(SAMPLING_CLAIMS)
    second = stages.extract("study", "genuine", 2, 0)
    assert second.status == "completed" and second.details["processed_chunks"] == 2
    assert stages.extract("study", "genuine", 2, 0).details["reused"]
    assert calls == ["new-1", "new-2", "new-3"]


def test_pipeline_selection_spreads_the_same_budget_across_paper_sections():
    db = mongomock.MongoClient().phase9_coverage
    repository = stage_module.ClaimRepository(db)
    headings = ["Abstract", "Introduction", "2 Methods", "3 Results", "4 Discussion", "5 Limitations", "References"]
    for index, label in enumerate(headings):
        db.paper_chunks.insert_one({"paper_id": "study", "chunk_id": f"section-{index}", "chunk_index": index,
                                    "page_number": max(1, index), "claim_extraction_status": "completed" if not index else "pending",
                                    "text": f"{label}\nMultiple observations describe the outcomes and scope of the investigation. " * 5})
    assert set(repository.representative_chunk_ids("study", 4)) == {f"section-{index}" for index in range(2, 6)}
    db.paper_chunks.update_one({"chunk_id": "section-3"}, {"$set": {"claim_extraction_status": "completed"}})
    assert "section-3" not in repository.representative_chunk_ids("study", 4, retry_failed=True)


def test_discovery_advances_past_an_existing_comparison(monkeypatch):
    db = mongomock.MongoClient().phase9_discovery
    settings = Settings(_env_file=None, llm_model_name="primary", verifier_model_name="secondary")
    old_id = add_comparison(db, settings)
    db.papers.update_many({}, {"$set": {"status": "processed"}})
    old = Candidate.model_validate(db.contradictions.find_one({"_id": old_id}))
    new_claim = old.left.model_copy(update={"claim_id": "claim-aa"})
    new = Candidate(left=new_claim, right=old.right, similarity_score=0.8, structural_signals={})
    db.research_claims.insert_one({
        **db.research_claims.find_one({"claim_id": old.left.claim_id}, {"_id": 0}),
        **new_claim.model_dump(), "claim_hash": new_claim.claim_id,
    })
    pages = []

    def discover(finder, source, target, after, *args):
        pages.append(after)
        return ([old], "claim-a", 1) if after is None else ([new], None, 1)

    monkeypatch.setattr(stage_module.StructuralSimilarityService, "discover", discover)
    stages = PipelineStages(db, settings, embedder=object())
    result = stages.discover("paper-a", "paper-b", "genuine", 2)
    new_id, = result.details["queued_comparison_ids"]
    assert pages == [None, "claim-a"] and result.details["scanned"] == 2
    assert result.details["comparison_ids"] == [new_id, old_id]
    assert db.contradictions.find_one({"_id": new_id})["processing_status"] == "pending"
    assert db.contradictions.find_one({"_id": old_id})["verification_status"] == "verified"


def test_verified_context_mismatch_reaches_gap_generation_and_preserves_empty_result():
    db = mongomock.MongoClient().phase9_mismatch
    settings = Settings(_env_file=None, llm_model_name="primary", verifier_model_name="secondary")
    comparison = add_comparison(db, settings, relationship="contextual_differences", mismatches=["population_context"])
    stages = PipelineStages(db, settings, embedder=object())
    provider = FakeClient({"candidates": []})
    stages.gaps = GapService(db, settings, provider)
    empty = stages.generate_comparison([comparison], "genuine")
    assert provider.calls == 1 and empty.reason == "no_gap_candidates"
    assert db.research_gaps.count_documents({}) == 0
