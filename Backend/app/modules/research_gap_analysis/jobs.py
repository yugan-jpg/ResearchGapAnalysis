"""Small idempotent MongoDB leases for bounded Phase 7 work."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError
from pymongo.errors import PyMongoError

from app.modules.claim_extraction.errors import (ClaimResponseValidationError, LLMAuthenticationError,
    LLMConfigurationError, LLMProviderError, LLMRateLimitError, LLMTimeoutError)
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable


class WorkInProgress(ValueError):
    pass


def failure_reason(error):
    if isinstance(error, EvidenceUnavailable) and error.reason in {"stale_evidence", "gap_token_budget_exceeded"}:
        return error.reason
    if isinstance(error, ClaimResponseValidationError) and error.reason in {
        "malformed_provider_response", "truncated_response", "response_schema_rejected",
        "candidate_validation_rejected", "duplicate_candidates", "provider_json_validate_failed",
        "scientific_validation_rejected",
    }:
        return error.reason
    for error_type, reason in ((EvidenceUnavailable, "evidence_changed"),
                               (ClaimResponseValidationError, "invalid_response"),
                               (LLMRateLimitError, "rate_limited"), (LLMTimeoutError, "provider_timeout"),
                               (LLMAuthenticationError, "provider_authentication"),
                               (LLMConfigurationError, "provider_configuration"),
                               (LLMProviderError, "provider_unavailable"), (PyMongoError, "storage_unavailable")):
        if isinstance(error, error_type):
            return reason
    return "internal_failure"


def acquire(collection, key, fields, settings, *, generation=False, timeout_seconds=None,
            reusable_statuses=("completed",), identity_fields=()):
    now = datetime.now(timezone.utc)
    lease = uuid4().hex
    # Covers bounded provider retries and quota waits; abandoned work can be retried.
    seconds = (settings.llm_max_retries + 1) * (settings.verifier_malformed_retries + 1) * (
        settings.llm_timeout_seconds + 2 * settings.groq_max_throttle_wait_seconds + 20) + 60
    if timeout_seconds is not None:
        seconds = timeout_seconds + 60
    elif generation:
        seconds = settings.gap_generation_timeout_seconds + 60
    initial = {"_id": key, **fields, "status": "processing", "lease_id": lease,
               "lease_until": now + timedelta(seconds=seconds), "created_at": now, "updated_at": now}
    try:
        collection.insert_one(initial)
        return initial, True
    except DuplicateKeyError:
        pass
    existing = collection.find_one({"_id": key})
    if existing and any(existing.get(field) != fields.get(field) for field in identity_fields):
        raise WorkInProgress("Another evaluation reserved this revision. Retry the request.")
    if existing and existing.get("status") in reusable_statuses:
        return existing, False
    result = collection.find_one_and_update(
        {"_id": key, "$or": [{"status": "failed"}, {"status": "processing", "lease_until": {"$lte": now}}]},
        {"$set": {"status": "processing", "lease_id": lease, "lease_until": now + timedelta(seconds=seconds),
                  "updated_at": now, "failure_reason": None}}, return_document=ReturnDocument.AFTER)
    if result is None:
        raise WorkInProgress("This request is already being processed.")
    return result, True


def finish(collection, job, values):
    result = collection.find_one_and_update(
        {"_id": job["_id"], "status": "processing", "lease_id": job["lease_id"]},
        {"$set": {**values, "updated_at": datetime.now(timezone.utc)},
         "$unset": {"lease_id": "", "lease_until": ""}}, return_document=ReturnDocument.AFTER)
    if result is None:
        raise WorkInProgress("Processing ownership changed; retry the request.")
    return result
