import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.routes import devils_advocate as routes
from app.core.config import Settings
from app.main import app
from app.modules.claim_extraction import llm_client
from app.modules.claim_extraction.errors import ClaimResponseValidationError, LLMRateLimitError
from app.modules.claim_extraction.usage import UsageMonitor
from app.modules.devils_advocate import evaluator, rebuttal
from app.modules.devils_advocate.service import CriticService
from app.modules.research_gap_analysis.service import GapService
from app.modules.research_gap_ranking.service import rank_gaps
from app.schemas.devils_advocate import CriticReviewResult
from app.schemas.research_gaps import ClaimReference
from test_critic_contract import synthetic_control
from test_devils_advocate import CriticClient, comparison_gap, response_for, retrieved_study, setup
from test_research_gaps import FakeClient, SAMPLING_CLAIMS, generate_limitation, insert_trusted_study, limitation_proposal


def test_debate_is_opt_in_and_persists_both_models_usage_and_the_final_ranking_input(setup, monkeypatch):
    db, settings, search = setup
    settings = settings.model_copy(update={"critic_max_retries": 2, "verifier_model_name": rebuttal.MODEL,
                                          "verifier_tokens_per_minute": 7600, "verifier_requests_per_minute": 16})
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    requests = []
    monitor = UsageMonitor()
    monkeypatch.setattr(llm_client, "usage_monitor", monitor)
    monkeypatch.setattr(routes, "get_database", lambda: db)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    def transport(url, *, headers, timeout, **request):
        body = request["json"]
        requests.append(body)
        second = body["model"] == rebuttal.MODEL
        payload = json.loads(body["messages"][1]["content"])
        raw = response_for(payload, "requires_revision" if second else "supported")
        usage = {"prompt_tokens": 400, "completion_tokens": 180, "total_tokens": 580}
        if second:
            usage["completion_tokens_details"] = {"reasoning_tokens": 100}
        return httpx.Response(200, json={"usage": usage, "choices": [{"finish_reason": "stop",
            "message": {"content": json.dumps(raw), "reasoning": "private reasoning"}}]})

    client = SimpleNamespace(post=transport)
    qwen = llm_client.QwenClaimClient(evaluator.provider_settings(settings), client)
    rebuttal_settings = rebuttal.provider_settings(settings)
    oss = llm_client.QwenClaimClient(rebuttal_settings, client)
    service = CriticService(db, settings, qwen, search, rebuttal_client=oss)
    monkeypatch.setattr(routes, "CriticService", lambda *args: service)
    api = TestClient(app)
    path = f"/api/research-gaps/{gap.gap_id}/devils-advocate"
    single = api.post(path, json={}).json()
    assert single["debate"] is None and len(requests) == 1
    debated = api.post(path, json={"debate": True}).json()
    assert debated["current"] and debated["assessment_id"] != single["assessment_id"]
    assert debated["result"]["verdict"] == "requires_revision"
    assert debated["debate"]["initial_review"] == single["result"]
    assert debated["diagnostics"]["attempts"][0]["reasoning_tokens"] is None
    attempt = debated["debate"]["diagnostics"]["attempts"][0]
    assert attempt["reasoning_tokens"] == 100 and attempt["completion_tokens"] == 180
    assert attempt["estimated_input_tokens"] == debated["debate"]["estimated_input_tokens"]
    assert attempt["reserved_completion_tokens"] == 2560
    assert rebuttal_settings.verifier_tokens_per_minute == 7600 and rebuttal_settings.verifier_requests_per_minute == 16
    assert requests[-1]["reasoning_effort"] == "low" and requests[-1]["include_reasoning"] is False
    assert '"summary":{"rationale":"short advisory conclusion","refs":[]}' in requests[-1]["messages"][0]["content"]
    assert "Independently check Qwen's material objections" in requests[-1]["messages"][0]["content"]
    qwen_payload = json.loads(requests[-2]["messages"][1]["content"])
    assert "A retrieved reference can come from the candidate paper" in requests[-2]["messages"][0]["content"]
    assert requests[-1]["max_completion_tokens"] == 2560
    packed = json.loads(requests[-1]["messages"][1]["content"])
    assert packed["initial_review"][0]["rationale"] == single["result"]["verdict_reason"]["rationale"]
    assert "paper_titles" not in packed
    assert qwen_payload["publications"] == packed["publications"]
    assert {ref for paper in packed["publications"].values() for ref in paper["refs"]} == {
        row["reference"] for row in packed["evidence"]
    }
    assert len(monitor._state) == 2 and monitor._state[("api.groq.com", rebuttal.MODEL)]["reported_tokens"] == 580
    assert api.post(path, json={"debate": True}).headers["X-Assessment-Reused"] == "true"
    assert len(requests) == 3 and service.get(single["assessment_id"], "genuine").current
    saved = service.get(debated["assessment_id"], "genuine")
    assert saved.current
    current_gap = service.gaps.get(gap.gap_id, "genuine")
    ranks = rank_gaps([current_gap], critics={gap.gap_id: saved})
    factor = next(item for item in ranks[0].factors if item.name == "critic")
    assert factor.score_adjustment == -3.0 and "after rebuttal" in factor.reason
    assert "private reasoning" not in saved.model_dump_json()
    db.papers.update_one({"paper_id": "paper-counter"}, {"$set": {"provenance": "unknown"}})
    redacted = service.get(debated["assessment_id"], "genuine")
    assert redacted.status == "stale" and redacted.result is redacted.debate is None and not redacted.evidence


@pytest.mark.parametrize(("failure", "reason"), [
    ("invented", "scientific_validation_rejected"), ("quota", "rate_limited"), ("truncated", "truncated_response"),
    ("summary_type", "response_schema_rejected"),
])
def test_rebuttal_failure_keeps_validated_first_review_and_never_retries(setup, failure, reason):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    qwen = CriticClient()

    def invalid(payload):
        output = response_for(payload)
        output["concerns"][0]["refs"] = ["private-text"]
        return output

    def summary_type(payload):
        output = response_for(payload)
        output["summary"] = "The data leave the question open."
        return output

    second = CriticClient({
        "invented": invalid, "quota": LLMRateLimitError("private-text", origin="local_preflight"),
        "truncated": ClaimResponseValidationError("private-text", "truncated_response"),
        "summary_type": summary_type,
    }[failure])
    svc = CriticService(db, settings, qwen, search, rebuttal_client=second)
    first, _ = svc.assess(gap.gap_id, "genuine", debate=True)
    assert first.current and first.result.verdict == "supported" and first.failure_reason is None
    assert first.debate.status == "incomplete" and first.debate.failure_reason == reason
    assert first.debate.initial_review is None and "private-text" not in first.model_dump_json()
    assert svc.assess(gap.gap_id, "genuine", debate=True) == (first, True)
    assert len(qwen.calls) == len(second.calls) == 1
    if failure == "invented":
        assert first.debate.diagnostics.output_field == "concerns.0.refs"
    if failure == "summary_type":
        assert first.debate.diagnostics.output_field == "summary"
        assert first.debate.diagnostics.structural_failure == "type"


def test_debate_carries_qualifying_citations_without_treating_them_as_trusted_claims(setup):
    db, settings, search = setup
    insert_trusted_study(db, "study", "chunk-study", SAMPLING_CLAIMS,
                        context="The authors cannot exclude biases due to this heterogeneity.")
    refs = [ClaimReference(paper_id="study", claim_id=claim_id) for claim_id, _, _ in SAMPLING_CLAIMS]
    gap = generate_limitation(GapService(db, settings, FakeClient({"candidates": [limitation_proposal()]})), refs)[0][0]

    def first(payload):
        output = response_for(payload)
        output["concerns"][0]["refs"].append("S1")
        return output

    def second(payload):
        assert "S1" in payload["initial_review"][1]["refs"]
        assert "S1" in payload["qualifier_passages"]
        assert all(row["reference"] != "S1" for row in payload["evidence"])
        original = next(paper for paper in payload["publications"].values() if "S1" in paper["refs"])
        assert {"L1", "S1"} <= set(original["refs"])
        output = response_for(payload, "requires_revision")
        output["summary"]["refs"] = ["S1"]
        return output

    service = CriticService(db, settings, CriticClient(first), search, rebuttal_client=CriticClient(second))
    assessment, _ = service.assess(gap.gap_id, "genuine", debate=True)
    saved = service.get(assessment.assessment_id, "genuine")
    assert saved.current and saved.debate.status == "completed"
    initial = saved.debate.initial_review.concerns[0]
    assert initial.context_refs == ["S1"] and len(initial.evidence_refs) == 1
    assert saved.result.verdict_reason.context_refs == ["S1"]
    assert saved.result.verdict_reason.basis == "contextual_evidence"
    assert saved.result.verdict_reason.evidence_refs == []
    context, = (row for row in saved.evidence if row.reference == "S1")
    assert context.kind == "source_context" and context.claim_id is None
    current_gap = service.gaps.get(gap.gap_id, "genuine")
    ranking = rank_gaps([current_gap], critics={gap.gap_id: saved})[0]
    factor = next(item for item in ranking.factors if item.name == "critic")
    assert factor.evidence_refs == [] and factor.score_adjustment == -3.0


@pytest.mark.parametrize(("debate", "prior_index"), [(False, 0), (True, -1), (True, -2), (True, -3)])
def test_previous_advisory_prompt_results_remain_current(setup, monkeypatch, debate, prior_index):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    service = CriticService(db, settings, CriticClient(), search, rebuttal_client=CriticClient())
    prepare = service._prepare

    def previous(gap_id, mode, *, debate=False):
        prepared = prepare(gap_id, mode, debate=debate)
        return replace(prepared, fingerprint=prepared.previous_wire_fingerprints[prior_index])

    # Save the same advisory shape with an earlier wire identity.
    with monkeypatch.context() as patch:
        patch.setattr(service, "_prepare", previous)
        old, _ = service.assess(gap.gap_id, "genuine", debate=debate)
    assert "context_refs" not in old.result.verdict_reason.model_dump(mode="json")
    historical = service.get(old.assessment_id, "genuine")
    assert historical.current and historical.result == old.result
    new, _ = service.assess(gap.gap_id, "genuine", old.assessment_id, debate=debate)
    assert new.current and new.assessment_id != old.assessment_id


def test_rebuttal_packing_preserves_whole_original_and_cited_passages_under_pressure():
    payload, *_ = synthetic_control("supported", debate=True)
    row = payload["evidence"][-1]
    payload["evidence"].extend({**row, "reference": f"R{i}", "quote": "Study observation " * 68} for i in range(2, 7))
    initial = CriticReviewResult(
        verdict="supported",
        verdict_reason={"basis": "logical_reasoning", "rationale": "The prior field work did not test the same comparison.",
                        "evidence_refs": []},
        concerns=[{"basis": "evidence", "rationale": "Only one sampling frame was observed.", "evidence_refs": ["R6"]}],
        recommended_revisions=["Clarify the sampling conditions."],
    )
    settings = rebuttal.provider_settings(Settings(_env_file=None, critic_rebuttal_tokens_per_minute=5650))
    packed, size, omitted = rebuttal.pack(settings, payload, initial)
    assert 0 < omitted < 5 and size["estimated_total_tokens"] <= size["safe_token_budget"]
    assert packed["qualifier_passages"] == payload["qualifier_passages"]
    exposed = {row["reference"]: row["quote"] for row in packed["evidence"]}
    assert {"L1", "L2", "R6"} <= set(exposed)
    assert {ref for paper in packed["publications"].values() for ref in paper["refs"]} == {*exposed, "S1"}
    assert all(exposed[row["reference"]] == row["quote"] for row in payload["evidence"] if row["reference"] in exposed)
    assert packed["retrieval_coverage"]["status"] == "incomplete"


def test_rebuttal_quota_size_preflight_keeps_initial_review_without_sending(setup):
    db, settings, search = setup
    settings = settings.model_copy(update={"critic_rebuttal_tokens_per_minute": 2700})
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    second = CriticClient()
    service = CriticService(db, settings, CriticClient(), search, rebuttal_client=second)
    result, _ = service.assess(gap.gap_id, "genuine", debate=True)
    assert result.current and not second.calls
    assert result.debate.failure_reason == "rebuttal_token_budget"
    assert result.debate.estimated_input_tokens > 0 and not result.debate.diagnostics.attempts


def test_rebuttal_respects_gpt_oss_usage_from_other_stages(setup, monkeypatch):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    monitor = UsageMonitor()
    monkeypatch.setattr(llm_client, "usage_monitor", monitor)
    monitor.observe(rebuttal.MODEL, {}, {"total_tokens": 7000}, 7000, provider="api.groq.com")
    transport = SimpleNamespace(post=lambda *args, **kwargs: pytest.fail("The exhausted model must not dispatch."))
    client = llm_client.QwenClaimClient(rebuttal.provider_settings(settings), transport)
    initial = CriticClient()
    assessment, _ = CriticService(db, settings, initial, search, rebuttal_client=client).assess(gap.gap_id, "genuine", debate=True)
    assert assessment.current and len(initial.calls) == 1
    assert assessment.debate.failure_reason == "rate_limited"
    assert assessment.debate.diagnostics.rate_limit_origin == "local_preflight"
    assert assessment.debate.diagnostics.attempts == []


def test_abandoned_debate_recovers_the_initial_review_without_redispatching(setup):
    db, settings, search = setup
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    qwen = CriticClient()

    class Interrupted(BaseException):
        pass

    def crash():
        raise Interrupted()

    second = CriticClient(during=crash)
    service = CriticService(db, settings, qwen, search, rebuttal_client=second)
    with pytest.raises(Interrupted):
        service.assess(gap.gap_id, "genuine", debate=True)
    collection = db.devils_advocate_assessments
    assert collection.find_one({"status": "processing"})["debate_checkpoint"]["result"]["verdict"] == "supported"
    collection.update_one({"status": "processing"}, {"$set": {"lease_until": datetime.now(timezone.utc) - timedelta(seconds=1)}})
    result, reused = service.assess(gap.gap_id, "genuine", debate=True)
    assert result.current and reused and result.result.verdict == "supported"
    assert result.debate.failure_reason == "rebuttal_interrupted"
    assert len(qwen.calls) == len(second.calls) == 1


def test_bad_initial_review_uses_one_attempt_and_never_sends_rebuttal(setup):
    db, settings, search = setup
    settings = settings.model_copy(update={"critic_max_retries": 2})
    gap = comparison_gap(db, settings)
    retrieved_study(db, search)
    qwen, second = CriticClient(lambda payload: '{"broken"'), CriticClient()
    review, _ = CriticService(db, settings, qwen, search, rebuttal_client=second).assess(gap.gap_id, "genuine", debate=True)
    assert review.status == "failed" and review.result is None
    assert len(qwen.calls) == 1 and not second.calls
