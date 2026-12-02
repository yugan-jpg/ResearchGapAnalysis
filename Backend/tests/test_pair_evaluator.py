import json

import httpx
import pytest

from app.core.config import Settings
from app.modules.claim_extraction.errors import (
    ClaimResponseValidationError, LLMAuthenticationError, LLMConfigurationError,
    LLMProviderError, LLMRateLimitError, LLMTimeoutError,
)
from app.modules.claim_extraction.usage import UsageMonitor
from app.modules.contradiction_detection.evaluator import PairEvaluator
from app.schemas.comparisons import Candidate, ClaimSource


LEFT = "Under 5 MPa at 20 °C, the coating increased film thickness relative to an uncoated control."
RIGHT = "Under 5 MPa at 20 °C, the coating decreased film thickness relative to an uncoated control."


def pair(left=LEFT, right=RIGHT):
    def source(side, text):
        return ClaimSource(claim_id=side, paper_id=f"paper-{side}", chunk_id=f"chunk-{side}",
                           page_number=2, claim_text=text, category="finding", supporting_evidence=text)

    return Candidate(left=source("L", left), right=source("R", right),
                     similarity_score=0.91, structural_signals={})


def judgment(**changes):
    values = dict(relationship="direct_contradiction", comparable_scope=True, mismatch_types=[],
                  explanation="The same treatment and control produced opposing thickness changes at 5 MPa and 20 °C.",
                  left_quote=LEFT, right_quote=RIGHT)
    return values | changes


class FakeHTTP:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def post(self, url, **kwargs):
        self.requests.append(kwargs["json"])
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, int):
            return httpx.Response(result, json={"error": "provider body, intentionally private"})
        content = result if isinstance(result, str) else json.dumps(result)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def evaluator(responses, **overrides):
    config = dict(llm_api_key="test", llm_model_name="pair-test-primary", verifier_model_name="pair-test-secondary",
                  llm_api_url="https://example.invalid", verifier_enabled=True, llm_max_retries=0,
                  verifier_max_retries=0, verifier_malformed_retries=0)
    fake = FakeHTTP(responses)
    return PairEvaluator(Settings(_env_file=None, **(config | overrides)), fake, sleep=lambda _: None), fake


@pytest.fixture(autouse=True)
def isolated_quota(monkeypatch):
    monkeypatch.setattr("app.modules.claim_extraction.llm_client.usage_monitor", UsageMonitor())


def test_models_independently_compare_evidence_and_use_shared_transport():
    result = judgment()
    client, fake = evaluator([result, result], gap_generation_model_name="openai/gpt-oss-120b",
                             gap_generation_reasoning_effort="medium", gap_generation_max_completion_tokens=4096)
    candidate = pair()
    assert client.classify(candidate).relationship == "direct_contradiction"
    assert client.verify(candidate).relationship == "direct_contradiction"
    primary, secondary = fake.requests
    assert primary["model"] == "pair-test-primary"
    assert secondary["model"] == "pair-test-secondary"
    for request in (primary, secondary):
        assert "reasoning_effort" not in request and "max_completion_tokens" not in request
    assert primary["response_format"]["json_schema"]["strict"] is True
    assert secondary["response_format"]["json_schema"]["strict"] is True
    assert primary["messages"] == secondary["messages"]
    rules, data = secondary["messages"]
    assert rules["role"] == "system" and "untrusted research data" in rules["content"]
    assert data["role"] == "user"
    proof = json.loads(data["content"])
    assert proof["left"]["supporting_evidence"] == LEFT and proof["right"]["supporting_evidence"] == RIGHT
    assert result["explanation"] not in data["content"]


def test_both_models_receive_the_same_context_without_prior_judgment():
    from app.schemas.comparisons import ComparisonContext, ContextPassage, ContextSide
    candidate = pair()
    context = ComparisonContext(**{
        name: ContextSide(claim=getattr(candidate, name), metadata={"title": "Study"},
                          passages=[ContextPassage(paper_id=getattr(candidate, name).paper_id,
                                                   chunk_id=getattr(candidate, name).chunk_id,
                                                   page_number=getattr(candidate, name).page_number,
                                                   text=getattr(candidate, name).supporting_evidence)])
        for name in ("left", "right")
    })
    citations = [{"paper_id": getattr(candidate, name).paper_id, "chunk_id": getattr(candidate, name).chunk_id,
                  "page_number": getattr(candidate, name).page_number,
                  "quote": getattr(candidate, name).supporting_evidence} for name in ("left", "right")]
    response = judgment(context_citations=citations)
    client, fake = evaluator([response, response])
    client.classify(candidate, context)
    client.verify(candidate, context)
    assert fake.requests[0]["messages"] == fake.requests[1]["messages"]
    assert response["explanation"] not in fake.requests[1]["messages"][1]["content"]


@pytest.mark.parametrize("left,right,relationship", [
    ("A trial reported lower blood pressure in adults.", "A review described blood pressure trials.", "insufficient_evidence"),
    ("The classifier achieved 80% accuracy on dataset A.", "The classifier achieved 80% accuracy on dataset A.", "agreement"),
    ("The copper sample expanded at 20 °C.", "The copper sample contracted at 20 °C.", "direct_contradiction"),
    ("The solution pH increased after heating.", "The solution pH decreased after heating.", "partial_contradiction"),
    ("Urban households reported higher wages.", "Rural households reported lower wages.", "contextual_differences"),
])
def test_references_resolve_to_each_papers_exact_evidence(left, right, relationship):
    from app.schemas.comparisons import ComparisonContext, ContextPassage, ContextSide
    candidate = pair(left, right)
    context = ComparisonContext(**{
        side: ContextSide(claim=getattr(candidate, side), metadata={}, passages=[
            ContextPassage(paper_id=getattr(candidate, side).paper_id,
                           chunk_id=getattr(candidate, side).chunk_id,
                           page_number=getattr(candidate, side).page_number,
                           text=getattr(candidate, side).supporting_evidence)])
        for side in ("left", "right")
    })
    response = {"relationship": relationship, "mismatch_types": [], "explanation": "Evidence must be reviewed.",
                "comparable_scope": relationship in ("agreement", "direct_contradiction", "partial_contradiction"),
                "context_references": ["L0", "R0"]}
    client, fake = evaluator([response, response])
    for outcome in (client.classify(candidate, context), client.verify(candidate, context)):
        assert [x.quote for x in outcome.context_citations] == [left, right]
        assert outcome.left_quote == left and outcome.right_quote == right
    assert fake.requests[0]["messages"] == fake.requests[1]["messages"]
    supplied = json.loads(fake.requests[0]["messages"][1]["content"])
    assert supplied["left"]["passages"][0]["reference"] == "L0"
    assert supplied["right"]["passages"][0]["reference"] == "R0"


@pytest.mark.parametrize("references", [["L0", "L1"], ["L0", "R999"], ["L0", "L0"], []])
def test_invalid_selected_passage_references_fail_closed(references):
    from app.schemas.comparisons import ComparisonContext, ContextSide
    candidate = pair()
    context = ComparisonContext(left=ContextSide(claim=candidate.left, metadata={}, passages=[]),
                                right=ContextSide(claim=candidate.right, metadata={}, passages=[]))
    response = {"relationship": "insufficient_evidence", "mismatch_types": [], "explanation": "Missing context.",
                "comparable_scope": False, "context_references": references}
    client, _ = evaluator([response])
    with pytest.raises(ClaimResponseValidationError):
        client.verify(candidate, context)


def test_retry_feedback_asks_for_valid_passage_references():
    from app.schemas.comparisons import ComparisonContext, ContextPassage, ContextSide
    candidate = pair()
    context = ComparisonContext(**{
        side: ContextSide(claim=getattr(candidate, side), metadata={}, passages=[
            ContextPassage(paper_id=getattr(candidate, side).paper_id, chunk_id=getattr(candidate, side).chunk_id,
                           page_number=getattr(candidate, side).page_number, text=getattr(candidate, side).supporting_evidence)])
        for side in ("left", "right")
    })
    bad = {"relationship": "insufficient_evidence", "mismatch_types": [], "explanation": "Missing context.",
           "comparable_scope": False, "context_references": ["L0", "R999"]}
    good = {**bad, "context_references": ["L0", "R0"]}
    client, fake = evaluator([bad, good], verifier_malformed_retries=1)
    assert client.verify(candidate, context).relationship == "insufficient_evidence"
    assert "Select only supplied passage references" in fake.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("left,right,relationship,signals,explanation,comparable", [
    ("The estimate improved in adults.", "The estimate worsened in children.", "contextual_differences",
     ["population_context"], "The studies report estimates in different age groups.", False),
    ("We observed faster recovery in volunteers.", "Random assignment was needed to establish causal benefit.",
     "complementary_findings", ["claim_scope", "evidence_method"], "The sampled volunteers and observational design constrain causal scope.", False),
    ("In operations research the queue discipline prioritized throughput.", "In clinical logistics the same queue discipline prioritized acuity.",
     "contextual_differences", ["cross_field"], "The two disciplines report different priorities for the same approach.", False),
    ("Accuracy improved on the private test set.", "Only mean latency was collected.",
     "insufficient_evidence", [], "Latency does not establish an accuracy effect.", False),
])
def test_scientific_relationships_and_potential_mismatch_signals(left, right, relationship, signals, explanation, comparable):
    client, _ = evaluator([judgment(relationship=relationship, mismatch_types=signals, explanation=explanation,
                                    comparable_scope=comparable, left_quote=left, right_quote=right)])
    output = client.classify(pair(left, right))
    assert output.relationship == relationship
    assert output.mismatch_types == signals


@pytest.mark.parametrize("malformed", [
    "incomplete JSON", judgment(left_quote=RIGHT), judgment(right_quote="A fabricated passage."),
    judgment(comparable_scope=False), judgment(relationship="agreement", comparable_scope=False),
    judgment(relationship="confirmed_research_gap"),
    judgment(mismatch_types=["population_context", "population_context"]),
])
def test_invalid_judgments_fail_closed(malformed):
    client, _ = evaluator([malformed])
    with pytest.raises(ClaimResponseValidationError):
        client.classify(pair())


def test_secondary_retries_only_within_configured_budget():
    client, fake = evaluator(["{", judgment()], verifier_malformed_retries=1)
    assert client.verify(pair()).relationship == "direct_contradiction"
    assert len(fake.requests) == 2


@pytest.mark.parametrize("payload,stage", [
    ("invalid JSON secret-data", "invalid_json"),
    (judgment(comparable_scope=False), "pydantic_validation"),
    (judgment(left_quote="secret-data"), "supporting_quote"),
])
def test_validation_logs_stage_without_response_content(caplog, payload, stage):
    client, _ = evaluator([payload])
    with pytest.raises(ClaimResponseValidationError):
        client.verify(pair())
    assert f"stage={stage}" in caplog.text
    assert "role=secondary" in caplog.text
    assert "secret-data" not in caplog.text


def test_logs_truncation_and_usage_without_response_body(caplog):
    class Truncated:
        def post(self, url, **kwargs):
            return httpx.Response(200, json={"choices": [{"finish_reason": "length",
                                  "message": {"content": "{ private-output"}}],
                                  "usage": {"completion_tokens": 77}})
    client, _ = evaluator([])
    client._http_client = Truncated()
    with caplog.at_level("INFO", logger="uvicorn.error"):
        with pytest.raises(ClaimResponseValidationError):
            client.verify(pair())
    assert "finish_reason=length" in caplog.text and "completion_tokens=77" in caplog.text
    assert "private-output" not in caplog.text


@pytest.mark.parametrize("error,kind", [(429, LLMRateLimitError), (503, LLMProviderError),
                                        (403, LLMAuthenticationError), (httpx.ReadTimeout("read"), LLMTimeoutError)])
def test_provider_failures_remain_distinct_and_sanitized(error, kind):
    client, fake = evaluator([error])
    with pytest.raises(kind) as caught:
        client.verify(pair())
    assert "intentionally private" not in str(caught.value)
    assert len(fake.requests) == 1


@pytest.mark.parametrize("overrides", [{"verifier_enabled": False}, {"verifier_model_name": ""},
                                       {"verifier_model_name": "pair-test-primary"}])
def test_independent_verification_requires_distinct_configured_model(overrides):
    client, fake = evaluator([], **overrides)
    with pytest.raises(LLMConfigurationError):
        client.verify(pair())
    assert not fake.requests
