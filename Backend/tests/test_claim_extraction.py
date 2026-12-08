import pytest
import mongomock
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.routes import claims as routes
from app.core.config import Settings
from app.main import app
from app.modules.claim_extraction import llm_client
from app.modules.claim_extraction.errors import (
    ClaimResponseValidationError,
    LLMRateLimitError,
    PaperNotFoundError,
)
from app.modules.claim_extraction.groq_verifier import VerificationOutcome
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.claim_extraction.repository import ClaimRepository
from app.modules.claim_extraction.service import ClaimExtractionService
from app.modules.claim_extraction.usage import UsageMonitor
from app.schemas.claims import (
    ClaimCategory,
    ClaimExtractionRequest,
    ClaimVerificationRequest,
    ExtractedClaim,
    LLMClaimPayload,
    VerificationVerdict,
)


class FakeHttpResponse:
    def __init__(self, status_code: int, body, headers=None) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def json(self):
        return self._body


class FakeHttpClient:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


class FakeClaimLLM:
    def __init__(self, claims: list[ExtractedClaim]) -> None:
        self.claims = claims
        self.calls = []

    def extract_claims(self, paper_id, chunk_id, page_number, chunk_text):
        self.calls.append((paper_id, chunk_id, page_number, chunk_text))
        return LLMClaimPayload(claims=self.claims)


def _settings(**overrides) -> Settings:
    values = {
        "llm_api_url": "https://provider.example.test/chat/completions",
        "llm_api_key": "test-key",
        "llm_model_name": "qwen3-8b",
        "llm_max_retries": 0,
        "claim_extraction_response_format": "json_schema",
    }
    values.update(overrides)
    return Settings(**values)


def _database_with_source_chunk():
    database = mongomock.MongoClient().phase4_test
    database.papers.insert_one({"paper_id": "paper-1"})
    database.paper_chunks.insert_one(
        {
            "chunk_id": "chunk-1",
            "paper_id": "paper-1",
            "chunk_index": 0,
            "page_number": 4,
            "text": "The intervention improved accuracy by 12% in the validation cohort. External validation was not performed.",
        }
    )
    return database


def test_qwen_client_validates_openai_compatible_json_response() -> None:
    response = FakeHttpResponse(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": '{"claims":[{"claim_text":"Accuracy improved by 12%.","category":"finding","supporting_evidence":"improved accuracy by 12%"}]}'
                    }
                }
            ]
        },
    )
    http_client = FakeHttpClient([response])
    claims = QwenClaimClient(_settings(), http_client=http_client, sleep=lambda _: None).extract_claims("paper-1", "chunk-1", 4, "improved accuracy by 12%")

    assert claims.claims[0].category == ClaimCategory.FINDING
    assert http_client.calls[0][0] == "https://provider.example.test/chat/completions"
    assert http_client.calls[0][1]["json"]["model"] == "qwen3-8b"


def test_qwen_client_rejects_invalid_claim_json() -> None:
    http_client = FakeHttpClient([FakeHttpResponse(200, {"choices": [{"message": {"content": "not-json"}}]})])

    with pytest.raises(ClaimResponseValidationError):
        QwenClaimClient(_settings(), http_client=http_client, sleep=lambda _: None).extract_claims("paper-1", "chunk-1", 4, "source text")


def test_qwen_client_reports_rate_limit_without_real_request() -> None:
    http_client = FakeHttpClient([FakeHttpResponse(429, {}, {"retry-after": "1"})])

    with pytest.raises(LLMRateLimitError):
        QwenClaimClient(_settings(), http_client=http_client, sleep=lambda _: None).extract_claims("paper-1", "chunk-1", 4, "source text")


def test_extraction_invalid_chunk_does_not_block_later_chunks_and_can_be_retried():
    database = _database_with_source_chunk()
    database.paper_chunks.update_one({"chunk_id": "chunk-1"}, {"$set": {"chunk_index": 0}})
    database.paper_chunks.insert_one({"chunk_id": "chunk-2", "paper_id": "paper-1", "chunk_index": 1,
                                      "page_number": 5, "text": "The experiment enrolled twenty people."})

    class PartialLLM:
        def extract_claims(self, paper_id, chunk_id, page_number, chunk_text):
            if chunk_id == "chunk-1":
                raise ClaimResponseValidationError("Invalid provider response.")
            return LLMClaimPayload(claims=[])

    service = ClaimExtractionService(ClaimRepository(database), PartialLLM(), "model")
    result = service.extract("paper-1", max_chunks=2)
    assert result.processed_chunks == 1 and result.remaining_chunks == 1
    assert result.failed_chunks == [{"chunk_id": "chunk-1", "reason": "malformed_response"}]
    assert database.paper_chunks.find_one({"chunk_id": "chunk-1"})["claim_extraction_status"] == "failed"
    assert database.paper_chunks.find_one({"chunk_id": "chunk-2"})["claim_extraction_status"] == "completed"
    assert service.extract("paper-1", max_chunks=1).processed_chunks == 0
    service.llm_client = FakeClaimLLM([])
    retried = service.extract("paper-1", max_chunks=1, retry_failed=True, chunk_ids=["chunk-1"])
    assert retried.processed_chunks == 1 and retried.remaining_chunks == 0
    assert "claim_extraction_failure_reason" not in database.paper_chunks.find_one({"chunk_id": "chunk-1"})


def test_chunk_status_endpoint_reports_failure_without_source_text(monkeypatch):
    database = _database_with_source_chunk()
    database.paper_chunks.update_one({"chunk_id": "chunk-1"}, {"$set": {
        "claim_extraction_status": "failed", "claim_extraction_failure_reason": "invalid_response",
    }})
    monkeypatch.setattr(routes, "get_database", lambda: database)
    result = routes.list_chunk_extraction_states("paper-1", extraction_status="failed", skip=0, limit=10)
    assert result["total"] == 1 and result["chunks"][0]["claim_extraction_failure_reason"] == "invalid_response"
    assert "text" not in result["chunks"][0]


def _bind_extraction_api(monkeypatch, database, *responses, **settings_overrides):
    settings = _settings(**({"verifier_enabled": False} | settings_overrides))
    transport = FakeHttpClient(responses)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_database", lambda: database)
    monkeypatch.setattr(routes, "QwenClaimClient", lambda cfg: QwenClaimClient(cfg, http_client=transport, sleep=lambda _: None))
    monkeypatch.setattr(llm_client, "usage_monitor", UsageMonitor())
    return TestClient(app)


@pytest.mark.parametrize("partial", [False, True])
def test_extraction_api_reports_sanitized_provider_failure_for_affected_chunk(monkeypatch, caplog, partial):
    database = _database_with_source_chunk()
    if partial:
        database.paper_chunks.insert_one({"chunk_id": "chunk-2", "paper_id": "paper-1", "chunk_index": 1,
                                          "page_number": 5, "text": "Private source passage goes here."})
        database.paper_chunks.insert_one({"chunk_id": "chunk-3", "paper_id": "paper-1", "chunk_index": 2,
                                          "page_number": 5, "text": "Do not attempt after the upstream schema failure."})
    failure = FakeHttpResponse(400, {"error": {"code": "json_validate_failed", "message": "private provider message",
                                              "failed_generation": "private failed generation"}},
                               {"Authorization": "Bearer private provider header"})
    replies = [FakeHttpResponse(200, {"claims": []}), failure] if partial else [failure]
    client = _bind_extraction_api(monkeypatch, database, *replies)
    response = client.post("/api/claims/extract/paper-1", json={"max_chunks": 3})
    assert response.status_code == (200 if partial else 502)
    body = response.json()
    expected = {"chunk_id": "chunk-2" if partial else "chunk-1", "reason": "provider_json_validate_failed",
                "upstream_status": 400, "provider_error_code": "json_validate_failed",
                "failure_category": "provider_schema_validation", "attempt_count": 1}
    if partial:
        assert body["failed_chunks"] == [expected]
        assert body["chunk_rejections"] == [{"chunk_id": "chunk-1", "evidence_mismatch": 0, "incomplete_claim": 0}]
        assert "claim_extraction_status" not in database.paper_chunks.find_one({"chunk_id": "chunk-3"})
    else:
        assert body["diagnostics"] == expected
        assert body["detail"] == "The provider could not produce schema-valid output."

    stored = client.get("/api/claims/chunks/paper-1", params={"extraction_status": "failed"})
    status_row = stored.json()["chunks"][0]
    diagnostics = {key: expected[key] for key in ("upstream_status", "provider_error_code", "failure_category", "attempt_count")}
    assert status_row["chunk_id"] == expected["chunk_id"]
    assert status_row["claim_extraction_failure_diagnostics"] == diagnostics
    assert "json_validate_failed" in caplog.text and expected["chunk_id"] in caplog.text
    for secret in ("test-key", "private provider message", "private failed generation", "private provider header",
                   "Private source passage"):
        assert secret not in response.text + stored.text + caplog.text


def test_extraction_rejection_counts_use_existing_check_order_and_clear_previous_failure(monkeypatch, caplog):
    database = _database_with_source_chunk()
    database.paper_chunks.update_one({"chunk_id": "chunk-1"}, {"$set": {
        "claim_extraction_status": "failed", "claim_extraction_failure_reason": "provider_unavailable",
        "claim_extraction_failure_diagnostics": {"upstream_status": 503, "failure_category": "provider_server_error",
                                                  "attempt_count": 1},
    }})
    original_quote = "The intervention improved accuracy by 12% in the validation cohort."
    invalid = [
        {"claim_text": "The intervention was independently reproduced.", "supporting_evidence": "private ungrounded text"},
        {"claim_text": "The intervention was associated with", "supporting_evidence": original_quote},
        {"claim_text": "The intervention was associated with", "supporting_evidence": "private ungrounded text"},
    ]
    provider_claims = [{"category": "finding", **claim} for claim in invalid]
    client = _bind_extraction_api(monkeypatch, database, FakeHttpResponse(200, {"claims": provider_claims}))
    with caplog.at_level("INFO"):
        response = client.post("/api/claims/extract/paper-1", json={"retry_failed": True, "chunk_ids": ["chunk-1"]})
    assert response.status_code == 200
    body = response.json()
    assert body["extraction_rejections"] == body["generated_claims"] == 3
    assert body["verification_rejected"] == body["stored_claims"] == 0
    counts = {"evidence_mismatch": 2, "incomplete_claim": 1}
    assert body["chunk_rejections"] == [{"chunk_id": "chunk-1", **counts}]
    status_response = client.get("/api/claims/chunks/paper-1")
    saved = status_response.json()["chunks"][0]
    assert saved["claim_extraction_rejection_counts"] == counts and saved["claim_extraction_rejected_count"] == 3
    assert "claim_extraction_failure_diagnostics" not in saved and "claim_extraction_failure_reason" not in saved
    assert "evidence_mismatch=2" in caplog.text and "incomplete_claim=1" in caplog.text
    assert "private ungrounded text" not in response.text + status_response.text + caplog.text


def test_failed_forced_extraction_preserves_previous_completed_diagnostics(monkeypatch):
    database = _database_with_source_chunk()
    counts = {"evidence_mismatch": 1, "incomplete_claim": 0}
    database.paper_chunks.update_one({"chunk_id": "chunk-1"}, {"$set": {
        "claim_extraction_status": "completed", "claim_extraction_rejection_counts": counts,
        "claim_extraction_rejected_count": 1,
    }})
    private_code = "private-provider-token"
    client = _bind_extraction_api(monkeypatch, database, FakeHttpResponse(503, {"error": {"code": private_code}}))
    response = client.post("/api/claims/extract/paper-1", json={"force": True, "chunk_ids": ["chunk-1"]})
    assert response.status_code == 502
    assert response.json()["diagnostics"] == {
        "chunk_id": "chunk-1", "reason": "provider_unavailable", "upstream_status": 503,
        "provider_error_code": None, "failure_category": "provider_server_error", "attempt_count": 1,
    }
    saved = client.get("/api/claims/chunks/paper-1").json()["chunks"][0]
    assert saved["claim_extraction_status"] == "completed" and saved["claim_extraction_rejection_counts"] == counts
    assert "claim_extraction_failure_diagnostics" not in saved
    assert private_code not in response.text


def test_extraction_api_does_not_echo_untrusted_exception_text_or_reason(monkeypatch, caplog):
    database = _database_with_source_chunk()
    client = _bind_extraction_api(monkeypatch, database)

    class UntrustedClient:
        def extract_claims(self, *args):
            raise ClaimResponseValidationError("private response text", "private reason")

    monkeypatch.setattr(routes, "QwenClaimClient", lambda _: UntrustedClient())
    response = client.post("/api/claims/extract/paper-1", json={"max_chunks": 1})
    assert response.status_code == 502
    assert response.json()["diagnostics"]["reason"] == "malformed_response"
    saved = client.get("/api/claims/chunks/paper-1")
    for secret in ("private response text", "private reason"):
        assert secret not in response.text + saved.text + caplog.text


def test_claim_extraction_uses_strict_schema_and_retries_malformed_response():
    bad = FakeHttpResponse(200, {"choices": [{"message": {"content": "not-json"}}]})
    good = FakeHttpResponse(200, {"choices": [{"message": {"content": '{"claims":[]}'}}]})
    http = FakeHttpClient([bad, good])
    result = QwenClaimClient(_settings(llm_max_retries=1), http_client=http, sleep=lambda _: None).extract_claims(
        "p", "c", 1, "Source text."
    )
    assert result.claims == []
    assert http.calls[0][1]["json"]["response_format"]["json_schema"]["strict"] is True
    assert "Previous output was invalid" in http.calls[1][1]["json"]["messages"][-1]["content"]


def test_schema_correction_still_requires_exact_evidence_and_independent_verification(monkeypatch, caplog):
    database = _database_with_source_chunk()
    quote = "The intervention improved accuracy by 12% in the validation cohort."
    invalid_quote = "The intervention improved accuracy by 12% everywhere."
    corrected = FakeHttpResponse(200, {"claims": [
        {"claim_text": "Validation accuracy improved by 12%.", "category": "finding", "supporting_evidence": quote},
        {"claim_text": "Overall accuracy improved by 12%.", "category": "finding", "supporting_evidence": invalid_quote},
    ]})
    client = _bind_extraction_api(monkeypatch, database, FakeHttpResponse(400, {"error": {"code": "json_validate_failed"}}),
                                  corrected, llm_max_retries=1, verifier_enabled=True)
    verified = []

    class Verifier:
        def __init__(self, settings):
            self.settings = settings

        def verify_batch(self, inputs):
            verified.extend(item.supporting_evidence for item in inputs)
            return {item.claim_id: VerificationOutcome(status="accepted", verdict=VerificationVerdict.ACCEPTED,
                                                        evidence_supported=True, numerical_consistency=True,
                                                        completeness=True, category_correct=True)
                    for item in inputs}

    monkeypatch.setattr(routes, "get_embedding_service", lambda: None)
    monkeypatch.setattr(routes, "GroqClaimVerifier", Verifier)
    with caplog.at_level("INFO", logger="uvicorn.error"):
        response = client.post("/api/claims/extract/paper-1", json={"chunk_ids": ["chunk-1"], "max_chunks": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["generated_claims"] == 2 and body["verification_accepted"] == body["stored_claims"] == 1
    assert body["chunk_rejections"] == [{"chunk_id": "chunk-1", "evidence_mismatch": 1, "incomplete_claim": 0}]
    assert verified == [quote] and body["claims"][0]["supporting_evidence"] == quote
    assert "reason=provider_json_validate_failed response_format=json_object attempts=1" in caplog.text
    assert invalid_quote not in caplog.text


@pytest.mark.parametrize("changes", [{"unexpected": "x"}, {"category": "invention"}, {"supporting_evidence": "x"},
                                     {"claim_text": None}])
def test_schema_correction_rejects_locally_invalid_claims(monkeypatch, changes):
    database = _database_with_source_chunk()
    claim = {"claim_text": "Validation accuracy improved by 12%.", "category": "finding",
             "supporting_evidence": "The intervention improved accuracy by 12% in the validation cohort."}
    client = _bind_extraction_api(monkeypatch, database, FakeHttpResponse(400, {"error": {"code": "json_validate_failed"}}),
                                  FakeHttpResponse(200, {"claims": [claim | changes]}), llm_max_retries=2)
    response = client.post("/api/claims/extract/paper-1", json={"max_chunks": 1})
    assert response.status_code == 502
    assert response.json()["diagnostics"] == {
        "chunk_id": "chunk-1", "reason": "invalid_response", "upstream_status": 200,
        "provider_error_code": None, "failure_category": "response_validation", "attempt_count": 2,
    }
    assert database.research_claims.count_documents({}) == 0


def test_claim_extraction_response_format_is_configurable_and_validated(monkeypatch):
    monkeypatch.delenv("CLAIM_EXTRACTION_RESPONSE_FORMAT", raising=False)
    assert Settings(_env_file=None).claim_extraction_response_format == "json_schema"
    monkeypatch.setenv("CLAIM_EXTRACTION_RESPONSE_FORMAT", "json_object")
    assert Settings(_env_file=None).claim_extraction_response_format == "json_object"
    monkeypatch.setenv("CLAIM_EXTRACTION_RESPONSE_FORMAT", "invalid")
    with pytest.raises(ValidationError, match="claim_extraction_response_format"):
        Settings(_env_file=None)


def test_claim_extraction_stores_only_exact_source_evidence_and_prevents_duplicates() -> None:
    database = _database_with_source_chunk()
    grounded_claim = ExtractedClaim(
        claim_text="The intervention improved validation accuracy by 12%.",
        category=ClaimCategory.FINDING,
        supporting_evidence="The intervention improved accuracy by 12% in the validation cohort.",
    )
    service = ClaimExtractionService(ClaimRepository(database), FakeClaimLLM([grounded_claim]), "qwen3-8b")

    first = service.extract("paper-1", max_chunks=10)
    repeated = service.extract("paper-1", max_chunks=10, force=True)

    stored = database.research_claims.find_one({"paper_id": "paper-1"})
    assert first.accepted_claims == 1
    assert repeated.duplicate_claims == 1
    assert database.research_claims.count_documents({}) == 1
    assert stored["chunk_id"] == "chunk-1"
    assert stored["page_number"] == 4
    assert stored["supporting_evidence"] in database.paper_chunks.find_one({"chunk_id": "chunk-1"})["text"]


def test_claim_extraction_rejects_fabricated_evidence() -> None:
    database = _database_with_source_chunk()
    fabricated_claim = ExtractedClaim(
        claim_text="The intervention was externally validated.",
        category=ClaimCategory.FINDING,
        supporting_evidence="The intervention was externally validated across hospitals.",
    )
    result = ClaimExtractionService(ClaimRepository(database), FakeClaimLLM([fabricated_claim]), "qwen3-8b").extract("paper-1", max_chunks=10)

    assert result.accepted_claims == 0
    assert result.rejected_claims == 1
    assert database.research_claims.count_documents({}) == 0


def test_missing_paper_and_request_validation() -> None:
    repository = ClaimRepository(mongomock.MongoClient().phase4_test)
    with pytest.raises(PaperNotFoundError):
        repository.ensure_paper("missing-paper")
    assert ClaimExtractionRequest(max_chunks=10).max_chunks == 10
    with pytest.raises(ValidationError):
        ClaimExtractionRequest(max_chunks=101)
    with pytest.raises(ValidationError):
        ClaimVerificationRequest(limit=101)
