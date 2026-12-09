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
from app.modules.pipeline import service as pipeline
from app.modules.pipeline.stages import StageResult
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
        result, _ = FeasibilityService(self.db, self.settings, FakeClient(feasibility())).assess(gap, mode)
        return StageResult("completed", {"assessment_id": result.assessment_id})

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
