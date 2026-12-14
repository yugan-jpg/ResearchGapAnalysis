from datetime import datetime, timedelta, timezone

import fitz
import mongomock
import pytest
from fastapi.testclient import TestClient

from app.api.routes import analysis, papers
from app.core.config import Settings
from app.db.indexes import initialize_database
from app.main import app
from app.modules.claim_extraction.errors import LLMRateLimitError
from app.modules.devils_advocate.service import CriticService
from app.modules.feasibility_checker.service import FeasibilityService
from app.modules.pipeline import service as pipeline, stages as stage_module
from app.modules.pipeline.stages import PipelineStages, StageResult
from app.modules.research_gap_analysis.service import GapService
from app.schemas.pipeline import AnalysisStart
from test_devils_advocate import CriticClient, Search, response_for
from test_research_gaps import FakeClient, add_comparison, feasibility, proposal


class Stages:
    """Deterministic upstream work with real candidate and assessment persistence."""

    def __init__(self, db, settings, comparison, search):
        self.db, self.settings, self.comparison, self.search = db, settings, comparison, search
        self.calls = []
        self.quota = False
        self.critic_failure = None
        self.empty = False

    def ingest(self, paper_ids, mode):
        self.calls.append(("ingest", tuple(paper_ids)))
        return StageResult("completed", {"paper_ids": paper_ids})

    def embed(self, paper, mode, limit):
        self.calls.append(("embed", paper))
        return StageResult("completed", {"embedded_chunks": 1})

    def extract(self, paper, mode, max_chunks, verification_limit, retry_failed=False):
        self.calls.append(("extract", paper, retry_failed))
        if self.quota:
            self.quota = False
            raise LLMRateLimitError("private provider text", retry_after=60)
        return StageResult("empty" if self.empty else "completed")

    def discover(self, paper, other, mode, limit):
        self.calls.append(("discover", paper, other))
        return StageResult("completed", {"comparison_ids": [self.comparison]})

    def detect(self, ids, mode):
        self.calls.append(("detect", tuple(ids)))
        return StageResult("completed", {"eligible_comparison_ids": ids})

    def generate_comparison(self, ids, mode):
        self.calls.append(("generate_comparison", tuple(ids)))
        gaps, _ = GapService(self.db, self.settings, FakeClient({"candidates": [proposal()]})).generate(ids, mode)
        return StageResult("completed", {"gap_ids": [gap.gap_id for gap in gaps]})

    def generate_limitation(self, paper, mode, limit):
        self.calls.append(("generate_limitation", paper))
        return StageResult("empty", {"gap_ids": []})

    def feasibility(self, gap, mode):
        result, reused = FeasibilityService(self.db, self.settings, FakeClient(feasibility())).assess(gap, mode)
        return StageResult("completed", {"assessment_id": result.assessment_id, "reused": reused})

    def critic(self, gap, mode):
        if self.critic_failure:
            return StageResult("failed", reason=self.critic_failure, needs_resume=True)
        client = CriticClient(lambda pack: response_for(pack, "insufficient_evidence"))
        result, _ = CriticService(self.db, self.settings, client, self.search).assess(gap, mode)
        assert result.current
        return StageResult("completed", {"assessment_id": result.assessment_id})


@pytest.fixture
def setup(monkeypatch):
    db = mongomock.MongoClient().phase9
    initialize_database(db)
    settings = Settings(_env_file=None, llm_model_name="qwen", verifier_model_name="oss")
    comparison = add_comparison(db, settings)
    db.papers.update_many({}, {"$set": {"status": "processed"}})
    adapters = Stages(db, settings, comparison, Search(monkeypatch))
    service = pipeline.PipelineService(db, settings, adapters)
    monkeypatch.setattr(analysis, "_service", lambda: service)
    return service, adapters


def finish(client, run_id):
    for _ in range(5):
        progress = client.get(f"/api/analysis/{run_id}").json()
        if not progress["can_continue"]:
            return progress
        response = client.post(f"/api/analysis/{run_id}/continue")
        assert response.status_code == 202, response.text
    pytest.fail("The run did not reach a terminal checkpoint")


@pytest.mark.parametrize("recovers", [False, True])
def test_terminal_quota_recovery_is_bounded_and_only_reopens_assessments(setup, monkeypatch, recovers):
    service, stages = setup
    monkeypatch.setattr(pipeline, "_steps_per_pass", 30)
    original = stages.feasibility
    calls = []

    def limited(gap, mode):
        calls.append(gap)
        if len(calls) == 1 or not recovers:
            raise LLMRateLimitError("Private quota response")
        return original(gap, mode)

    monkeypatch.setattr(stages, "feasibility", limited)
    stages.critic_failure = "scientific_validation_rejected"
    client = TestClient(app)
    path = "/api/analysis/" + client.post("/api/analysis", json={"paper_ids": ["paper-a", "paper-b"]}).json()["run_id"]
    before = client.get(path + "/results").json()
    assert client.post(path + "/continue").status_code == 429 and len(calls) == 1
    service.runs.update_one({"_id": before["run"]["run_id"]},
                            {"$set": {"updated_at": datetime.now(timezone.utc) - timedelta(minutes=2)}})
    assert client.get(path).json()["can_continue"]
    upstream = list(stages.calls)
    assert client.post(path + "/continue").status_code == 202
    result = client.get(path + "/results").json()
    assert stages.calls == upstream and calls == calls[:1] * 2
    assert result["candidates"][0]["gap"] == before["candidates"][0]["gap"]
    assert bool(result["candidates"][0]["feasibility"]) is recovers
    assert result["candidates"][0]["critic_outcome"] == before["candidates"][0]["critic_outcome"]
    assert client.post(path + "/continue").status_code == 409


@pytest.mark.parametrize("critic_failure", [None, "scientific_validation_rejected", "rate_limited"])
def test_api_returns_ranked_citations_and_keeps_gaps_after_critic_failure(setup, critic_failure):
    service, stages = setup
    stages.critic_failure = critic_failure
    client = TestClient(app)
    started = client.post("/api/analysis", json={"paper_ids": ["paper-a", "paper-b"], "question": "Compare friction"})
    assert started.status_code == 202, started.text
    run_id = started.json()["run_id"]
    progress = finish(client, run_id)
    assert progress["status"] == ("partial" if critic_failure else "completed")
    assert stages.calls.count(("embed", "paper-a")) == 1
    assert stages.calls.count(("detect", (stages.comparison,))) == 1
    response = client.get(f"/api/analysis/{run_id}/results")
    assert response.status_code == 200, response.text
    row, = response.json()["candidates"]
    assert row["ranking"]["rank"] == 1
    assert {e["paper_id"] for e in row["gap"]["evidence"]} == {"paper-a", "paper-b"}
    assert all(e["quote"] and e["page_number"] == 1 for e in row["gap"]["evidence"])
    assert row["feasibility"]["current"] is True
    if critic_failure:
        assert row["critic"] is None and row["critic_outcome"]["reason"] == critic_failure
    else:
        assert row["critic"]["result"]["verdict"] == "insufficient_evidence"
    service.db.papers.update_one({"paper_id": "paper-b"}, {"$set": {"provenance": "unknown"}})
    assert client.get(f"/api/analysis/{run_id}/results").json()["candidates"] == []


def test_pipeline_rate_limit_defers_and_resumes_the_same_work_item(setup):
    service, stages = setup
    stages.quota = True
    client = TestClient(app)
    run_id = client.post("/api/analysis", json={"paper_ids": ["paper-a"]}).json()["run_id"]
    paused = client.get(f"/api/analysis/{run_id}").json()
    assert paused["status"] == "paused" and paused["reason"] == "rate_limited"
    assert 0 < paused["retry_after_seconds"] <= 60
    wait = client.post(f"/api/analysis/{run_id}/continue")
    assert wait.status_code == 429 and int(wait.headers["retry-after"]) > 0
    service.runs.update_one({"_id": run_id}, {"$set": {"retry_at": datetime.now(timezone.utc) - timedelta(seconds=1)}})
    assert finish(client, run_id)["status"] == "completed"
    assert [item for item in stages.calls if item[0] == "extract"] == [
        ("extract", "paper-a", False), ("extract", "paper-a", True),
    ]
    assert stages.calls.count(("embed", "paper-a")) == 1


@pytest.mark.parametrize("can_fit", [True, False])
def test_resume_gap_quota_checkpoint_keeps_prior_candidates(setup, monkeypatch, can_fit):
    service, stages = setup
    attempted = []

    def generate_limitation(paper, mode, limit):
        attempted.append(paper)
        if len(attempted) == 1:
            raise LLMRateLimitError("Previous quota preflight", origin="local_preflight")
        if paper == "paper-a" and not can_fit:
            limited = stages.settings.model_copy(update={"gap_generation_max_request_tokens": 1})
            GapService(service.db, limited, FakeClient({"candidates": []})).generate([stages.comparison], mode)
        return StageResult("empty", {"gap_ids": []})

    monkeypatch.setattr(stages, "generate_limitation", generate_limitation)
    client = TestClient(app)
    run_id = client.post("/api/analysis", json={"paper_ids": ["paper-a", "paper-b"], "include_critic": False}).json()["run_id"]
    paused = client.get(f"/api/analysis/{run_id}").json()
    assert paused["status"] == "paused" and paused["reason"] == "rate_limited" and paused["can_continue"]
    units = next(stage for stage in paused["stages"] if stage["stage"] == "gap_generation")["units"]
    prior, deferred = units
    assert prior["status"] == "completed" and prior["details"]["gap_ids"]
    assert deferred["status"] == "deferred" and deferred["key"] == "paper-a"

    resumed = finish(client, run_id)
    units = next(stage for stage in resumed["stages"] if stage["stage"] == "gap_generation")["units"]
    assert units[0] == prior and resumed["status"] == ("completed" if can_fit else "partial")
    assert not resumed["can_continue"] and units[1]["reason"] == (None if can_fit else "gap_token_budget_exceeded")
    assert attempted == ["paper-a", "paper-a", "paper-b"]
    assert stages.calls.count(("generate_comparison", (stages.comparison,))) == 1
    candidates = client.get(f"/api/analysis/{run_id}/results").json()["candidates"]
    assert [row["gap"]["gap_id"] for row in candidates] == prior["details"]["gap_ids"]


@pytest.mark.parametrize("outcome", ["recovered", "exhausted", "oversized", "legacy"])
def test_assessment_quota_continuation_preserves_checkpoints_and_updates_ranking(setup, monkeypatch, outcome):
    service, stages = setup
    monkeypatch.setattr(pipeline, "_steps_per_pass", 30)
    questions = ["What explains the opposing friction responses?", "How does humidity affect measurements of steel friction?",
                 "Does sample thickness alter the magnitude of the loading effect?"]

    def generate(ids, mode):
        fake = FakeClient({"candidates": [proposal(research_question=question) for question in questions]})
        gaps, _ = GapService(service.db, stages.settings, fake).generate(ids, mode)
        return StageResult("completed", {"gap_ids": [gap.gap_id for gap in gaps]})

    requested = []

    def critique(payload):
        question = payload["research_question"]
        requested.append(question)
        if question == questions[1]:
            if outcome == "oversized":
                raise LLMRateLimitError("Private text", origin="local_preflight", request_too_large=True)
            if requested.count(question) == 1 or outcome == "exhausted":
                raise LLMRateLimitError("Private text", origin="local_preflight", retry_after=13)
        verdict = "requires_revision" if question == questions[2] else "insufficient_evidence"
        return response_for(payload, verdict)

    client = TestClient(app)
    transport = CriticClient(critique)
    monkeypatch.setattr(stages, "generate_comparison", generate)
    monkeypatch.setattr(stages, "critic", lambda *args, **kwargs: PipelineStages.critic(stages, *args, **kwargs))
    monkeypatch.setattr(stage_module, "CriticService", lambda *args, **kwargs:
                        CriticService(service.db, stages.settings, transport, stages.search))
    stages.embedder = stages.search
    run_id = client.post("/api/analysis", json={"paper_ids": ["paper-a", "paper-b"]}).json()["run_id"]
    progress = client.get(f"/api/analysis/{run_id}").json()
    by_stage = {stage["stage"]: stage for stage in progress["stages"]}
    outcomes = by_stage["devils_advocate"]["units"]
    first_id = outcomes[0]["details"]["assessment_id"]
    previous_id = outcomes[1]["details"]["assessment_id"]
    first_response = client.get(f"/api/analysis/{run_id}/results").json()["candidates"]
    assert len(first_response) == 3
    if outcome == "oversized":
        assert progress["status"] == "partial" and not progress["can_continue"]
        assert outcomes[1]["reason"] == "critic_token_budget" and outcomes[2]["status"] == "completed"
        assert requested == questions
        return

    assert progress["status"] == "paused" and progress["retry_after_seconds"] > 0
    assert outcomes[1]["status"] == "deferred" and requested == questions[:2]
    assert client.post(f"/api/analysis/{run_id}/continue").status_code == 429
    if outcome == "legacy":
        # Preserve the shape of a saved run made before optional quota continuation.
        snapshots = progress["stages"]
        outcomes[1]["status"] = "failed"
        pending = next(row for row in first_response if row["gap"]["research_question"] == questions[2])
        outcomes.append({"key": pending["gap"]["gap_id"], "status": "skipped", "reason": "earlier_quota_limit", "details": {}})
        by_stage["feasibility"]["status"] = "partial"
        by_stage["feasibility"]["units"][1].update(status="failed", reason="provider_json_validate_failed", details={})
        by_stage["devils_advocate"]["status"] = "partial"
        by_stage["ranking"].update(status="completed", units=[{"key": "ranking", "status": "completed", "details": {"ranked_count": 3}}])
        service.runs.update_one({"_id": run_id}, {"$set": {"status": "partial", "reason": "some_stages_incomplete", "stages": snapshots},
                                                    "$unset": {"assessment_recovery_initialized": "", "retry_at": ""}})
        assert client.get(f"/api/analysis/{run_id}").json()["can_continue"]
    else:
        service.runs.update_one({"_id": run_id}, {"$unset": {"retry_at": ""}})

    assert client.post(f"/api/analysis/{run_id}/continue").status_code == 202
    latest = client.get(f"/api/analysis/{run_id}/results").json()
    outcome_units = next(stage["units"] for stage in latest["run"]["stages"] if stage["stage"] == "devils_advocate")
    if outcome == "legacy":
        feasibility_units = next(stage["units"] for stage in latest["run"]["stages"] if stage["stage"] == "feasibility")
        assert all(unit["status"] == "completed" for unit in feasibility_units)
        assert next(unit for unit in feasibility_units if unit["key"] == outcomes[1]["key"])["details"]["reused"]
    assert outcome_units[0]["details"]["assessment_id"] == first_id
    assert outcome_units[1]["reason"] == ("assessment_quota_retry_exhausted" if outcome == "exhausted" else None)
    assert outcome_units[2]["status"] == "completed"
    assert service.db.devils_advocate_assessments.find_one({"_id": previous_id})["status"] == "failed"
    assert service.db.devils_advocate_assessments.count_documents({"reevaluated_from": previous_id}) == 1
    assert client.post(f"/api/analysis/{run_id}/continue").status_code == (429 if outcome == "exhausted" else 409)
    assert requested == [questions[0], questions[1], questions[1], questions[2]]
    assert {row["gap"]["gap_id"] for row in first_response} == {row["gap"]["gap_id"] for row in latest["candidates"]}
    for row in latest["candidates"]:
        if row["gap"]["research_question"] == questions[2]:
            original = next(prior for prior in first_response if prior["gap"]["gap_id"] == row["gap"]["gap_id"])
            assert row["critic"]["current"] and row["ranking"]["assessed_weight"] > original["ranking"]["assessed_weight"]
    if outcome == "exhausted":
        # A separate, explicit retry can succeed after this terminal quota outcome.
        previous_id = outcome_units[1]["details"]["assessment_id"]
        gap_id = outcome_units[1]["key"]
        transport.result = response_for
        rebuttal = CriticClient(lambda pack: response_for(pack, "requires_revision"))
        critic = CriticService(service.db, stages.settings, transport, stages.search, rebuttal_client=rebuttal)
        standalone, _ = critic.assess(gap_id, "genuine", reevaluate_from=previous_id, debate=True)
        assert standalone.current
        dispatch_count = len(transport.calls)
        path = f"/api/analysis/{run_id}/continue"
        assert client.post(path, params={"critic_assessment_id": previous_id}).status_code == 409
        for _ in range(2):
            applied = client.post(path, params={"critic_assessment_id": standalone.assessment_id})
            assert applied.status_code == 202 and applied.json()["status"] == "completed"
        assert len(transport.calls) == dispatch_count and len(rebuttal.calls) == 1
        reranked = client.get(f"/api/analysis/{run_id}/results").json()["candidates"]
        assert {item["gap"]["gap_id"] for item in reranked} == {item["gap"]["gap_id"] for item in latest["candidates"]}
        repaired = next(item for item in reranked if item["gap"]["gap_id"] == gap_id)
        assert repaired["ranking"]["critic_assessment_id"] == standalone.assessment_id
        assert repaired["critic"]["debate"]["initial_review"]["verdict"] == "supported"
        assert repaired["critic"]["result"]["verdict"] == "requires_revision"


def test_interrupted_lease_preserves_completed_steps_and_empty_results(setup, monkeypatch):
    service, stages = setup
    stages.empty = True
    monkeypatch.setattr(pipeline, "_steps_per_pass", 2)
    client = TestClient(app)
    run_id = client.post("/api/analysis", json={"paper_ids": ["paper-a"]}).json()["run_id"]
    assert client.get(f"/api/analysis/{run_id}").json()["reason"] == "pass_limit"
    service.runs.update_one({"_id": run_id}, {"$set": {"status": "running", "lease_id": "expired",
                                                       "lease_until": datetime.now(timezone.utc) - timedelta(seconds=1)}})
    interrupted = client.get(f"/api/analysis/{run_id}").json()
    assert interrupted["status"] == "paused" and interrupted["reason"] == "worker_interrupted"
    assert finish(client, run_id)["status"] == "completed"
    assert stages.calls == [("ingest", ("paper-a",)), ("embed", "paper-a"), ("extract", "paper-a", False)]
    assert client.get(f"/api/analysis/{run_id}/results").json()["candidates"] == []


def test_pipeline_upload_waits_for_provenance_review(setup, monkeypatch):
    service, stages = setup
    monkeypatch.setattr(papers, "get_database", lambda: service.db)
    monkeypatch.setattr(papers, "get_settings", lambda: service.settings)
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((70, 70), "The published study observed instrument calibration across field stations.")
        data = pdf.tobytes()
    client = TestClient(app)
    response = client.post("/api/analysis/upload", files={"file": ("study.pdf", data, "application/pdf")})
    assert response.status_code == 202, response.text
    row = response.json()
    paper_id, = row["request"]["paper_ids"]
    assert row["status"] == "awaiting_provenance" and row["can_continue"] is False
    assert client.post(f"/api/analysis/{row['run_id']}/continue").json()["detail"]["code"] == "provenance_review_required"
    assert not stages.calls
    assert service.db.papers.find_one({"paper_id": paper_id})["provenance"] == "unknown"
    service.db.papers.update_one({"paper_id": paper_id}, {"$set": {"provenance": "genuine"}})
    assert finish(client, row["run_id"])["status"] == "completed"
    assert stages.calls[0] == ("ingest", (paper_id,))
