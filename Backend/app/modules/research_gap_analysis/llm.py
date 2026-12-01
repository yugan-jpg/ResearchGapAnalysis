"""Use the existing monitored provider transport and bounded structured retries."""
import json
import logging
import random
import time

from pydantic import ValidationError

from app.modules.claim_extraction.errors import (ClaimResponseValidationError, LLMRateLimitError,
    LLMTimeoutError, LLMTransientProviderError)
from app.modules.claim_extraction.llm_client import QwenClaimClient, strict_response_format

logger = logging.getLogger("uvicorn.error").getChild("research_gaps")
SCIENTIFIC_GROUNDING = """Limit absence statements to what the supplied evidence reports unless it establishes broader coverage.
Distinguish possible bias from demonstrated bias, and observed association from causation.
Ask a neutral, observable question that allows for no difference or an unexpected direction.
Treat data access, comparability, and feasibility as unknown unless the evidence establishes them."""
PROVIDER_VALIDATION_REASONS = {"truncated_response", "provider_json_validate_failed"}


class DuplicateCandidates(ValueError):
    """The model returned more than one candidate for the same normalized question."""


def structured_messages(instructions, payload):
    return [{"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def structured(client: QwenClaimClient, settings, model, name, instructions, payload, validate, sleep=time.sleep,
               *, generation=False, clock=time.monotonic):
    messages = structured_messages(instructions, payload)
    response_format = strict_response_format(model, name)
    options = {}
    deadline = None
    validation_failures = 0
    attempts = settings.verifier_malformed_retries + 1
    if generation:
        attempts = settings.llm_max_retries + 1
        deadline = clock() + settings.gap_generation_timeout_seconds
        options = {"deadline": deadline, "max_completion_tokens": settings.gap_generation_max_completion_tokens}
    for attempt in range(attempts):
        if deadline is not None and clock() >= deadline:
            raise LLMTimeoutError("The gap generation deadline elapsed.")
        candidate_count = None
        try:
            raw = client.structured_completion(messages, response_format, **options)
        except (LLMRateLimitError, LLMTimeoutError, LLMTransientProviderError) as error:
            if not generation or attempt + 1 >= attempts or (isinstance(error, LLMRateLimitError) and not error.retryable):
                raise
            # The monitor already schedules against Retry-After and the quota reset.
            retry_after = error.retry_after if isinstance(error, LLMRateLimitError) else None
            delay = 0 if retry_after is not None else min(2 ** attempt, 8) + random.uniform(0, 0.5)
            if (retry_after is not None and retry_after > settings.groq_max_throttle_wait_seconds
                    or clock() + (retry_after if retry_after is not None else delay) >= deadline):
                raise
            logger.warning("Gap provider retry task=%s failure=%s next_attempt=%d/%d", name, type(error).__name__,
                           attempt + 2, attempts)
            if delay:
                sleep(delay)
            continue
        except ClaimResponseValidationError as error:
            reason = error.reason if error.reason in PROVIDER_VALIDATION_REASONS else "malformed_provider_response"
        else:
            try:
                result = model.model_validate_json(raw)
            except ValidationError as error:
                reason = ("malformed_provider_response" if any(issue["type"] == "json_invalid" for issue in error.errors())
                          else "response_schema_rejected")
            else:
                candidates = getattr(result, "candidates", None)
                candidate_count = len(candidates) if candidates is not None else None
                try:
                    validate(result)
                except DuplicateCandidates:
                    reason = "duplicate_candidates"
                except ValueError:
                    reason = "candidate_validation_rejected"
                else:
                    if deadline is not None and clock() >= deadline:
                        raise LLMTimeoutError("The gap generation deadline elapsed.")
                    return result
        logger.warning("Structured response rejected task=%s reason=%s attempt=%d parsed_candidates=%s",
                       name, reason, attempt + 1, candidate_count)
        validation_failures += 1
        delay = min(2 ** attempt, 8)
        if (attempt + 1 >= attempts or validation_failures > settings.verifier_malformed_retries
                or (deadline is not None and clock() + delay >= deadline)):
            raise ClaimResponseValidationError("The provider returned an invalid or unsupported structured response.",
                                               reason) from None
        correction = ("The previous response was incomplete. Return shorter JSON within the completion budget."
                      if reason == "truncated_response" else
                      "The previous response was invalid. Return the required schema and only supplied evidence references.")
        messages = messages[:2] + [{"role": "user", "content":
                                   correction}]
        sleep(delay)
