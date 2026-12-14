"""Use the existing monitored provider transport and bounded structured retries."""
import json
import logging
import random
import time

from pydantic import ValidationError

from app.modules.claim_extraction.errors import (ClaimResponseValidationError, LLMRateLimitError,
    LLMTimeoutError, LLMTransientProviderError)
from app.modules.claim_extraction.llm_client import (QwenClaimClient, request_token_estimate, safe_request_token_budget,
    strict_response_format, structured_payload)
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable

logger = logging.getLogger("uvicorn.error").getChild("research_gaps")
SCIENTIFIC_GROUNDING = """Limit absence statements to what the supplied evidence reports unless it establishes broader coverage.
Keep related-work limitations attached to the studies that reported them, including in the question's premise.
Distinguish possible bias from demonstrated bias, and observed association from causation.
Ask a neutral, observable question that allows for no difference or an unexpected direction.
Treat data access, comparability, and feasibility as unknown unless the evidence establishes them."""
PROVIDER_VALIDATION_REASONS = {"truncated_response", "provider_json_validate_failed"}


class DuplicateCandidates(ValueError):
    """The model returned more than one candidate for the same normalized question."""


class ScientificValidationError(ValueError):
    """A domain rule with a fixed identifier and model-safe guidance."""

    def __init__(self, code, guidance, *, field_path=None):
        super().__init__(code)
        self.code = code
        self.guidance = guidance
        self.field_path = field_path


def _schema_diagnostics(issues, response_format):
    schema = response_format["json_schema"]["schema"]
    fields = {field for node in (schema, *schema.get("$defs", {}).values()) for field in node.get("properties", {})}
    details = []
    for issue in issues[:5]:
        parts = [str(part) if isinstance(part, int) or part in fields else "<field>" for part in issue["loc"]]
        details.append(f"{'.'.join(parts) or '<root>'} ({issue['type']})")
    return "; ".join(details)


def structured_messages(instructions, payload, *, compact=False):
    return [{"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":") if compact else None)}]


def generation_parameters(settings):
    """Share the effective provider settings between dispatch and cache identity."""
    return {
        "model_name": settings.gap_generation_model_name or settings.llm_model_name,
        "reasoning_effort": settings.gap_generation_reasoning_effort,
        "max_completion_tokens": settings.gap_generation_max_completion_tokens,
    }


def generation_request(settings, messages, response_format):
    return structured_payload(messages=messages, response_format=response_format, **generation_parameters(settings))


def generation_token_budget(settings):
    ceiling = settings.gap_generation_max_request_tokens
    known = safe_request_token_budget(settings, generation_parameters(settings)["model_name"])
    return min(ceiling, known) if known is not None else ceiling


def structured(client: QwenClaimClient, settings, model, name, instructions, payload, validate, sleep=time.sleep,
               *, generation=False, comparison_generation=False, assessment_timeout_seconds=None, clock=time.monotonic,
               json_mode=False, completion_options=None, assessment_name="feasibility assessment",
               response_format=None, on_validation_failure=None, parse_response=None, on_contract_failure=None,
               json_contract=None, max_assessment_attempts=3, compact_payload=False):
    response_format = response_format or strict_response_format(model, name)
    provider_format = response_format
    if json_mode:
        instructions += json_contract or ("\nReturn one JSON object conforming to this schema:\n" + json.dumps(
            response_format["json_schema"]["schema"], separators=(",", ":")))
        provider_format = {"type": "json_object"}
    messages = structured_messages(instructions, payload, compact=compact_payload)
    options = {}
    deadline = None
    validation_failures = 0
    assessment = assessment_timeout_seconds is not None
    targeted_feedback = assessment or comparison_generation
    validation_retries = settings.verifier_malformed_retries
    if targeted_feedback:
        validation_retries = min(validation_retries, 1)
    attempts = validation_retries + 1
    deadline_message = f"The {assessment_name} deadline elapsed." if assessment else "The gap generation deadline elapsed."
    if generation:
        attempts = settings.llm_max_retries + 1
        timeout = settings.gap_generation_timeout_seconds
        if comparison_generation:
            attempts = min(attempts, 3)
            timeout = min(timeout, 180)
        deadline = clock() + timeout
        options = {"deadline": deadline, **generation_parameters(settings)}
    elif assessment:
        attempts = min(settings.llm_max_retries + 1, max_assessment_attempts)
        deadline = clock() + assessment_timeout_seconds
        options = {"deadline": deadline, **(completion_options or {})}
    for attempt in range(attempts):
        if deadline is not None and clock() >= deadline:
            raise LLMTimeoutError(deadline_message)
        candidate_count = None
        detail = ""
        guidance = ""
        field_path = None
        try:
            raw = client.structured_completion(messages, provider_format, **options)
        except (LLMRateLimitError, LLMTimeoutError, LLMTransientProviderError) as error:
            if generation and isinstance(error, LLMRateLimitError) and error.request_too_large:
                raise EvidenceUnavailable("The gap request exceeds the safe per-minute token budget.",
                                          "gap_token_budget_exceeded") from error
            if targeted_feedback:
                logger.warning("Structured provider failure task=%s type=%s attempt=%d/%d",
                               name, type(error).__name__, attempt + 1, attempts)
            if (deadline is None or attempt + 1 >= attempts or (targeted_feedback and validation_failures)
                    or (isinstance(error, LLMRateLimitError) and not error.retryable)):
                raise
            # The monitor already schedules against Retry-After and the quota reset.
            retry_after = error.retry_after if isinstance(error, LLMRateLimitError) else None
            delay = 0 if retry_after is not None else min(2 ** attempt, 8) + random.uniform(0, 0.5)
            if (retry_after is not None and retry_after > settings.groq_max_throttle_wait_seconds
                    or clock() + (retry_after if retry_after is not None else delay) >= deadline):
                raise
            logger.warning("Structured provider retry task=%s failure=%s next_attempt=%d/%d", name, type(error).__name__,
                           attempt + 2, attempts)
            if delay:
                sleep(delay)
            continue
        except ClaimResponseValidationError as error:
            reason = error.reason if error.reason in PROVIDER_VALIDATION_REASONS else "malformed_provider_response"
        else:
            parsed = False
            try:
                result = parse_response(raw) if parse_response is not None else model.model_validate_json(raw)
                parsed = True
                candidates = getattr(result, "candidates", None)
                candidate_count = len(candidates) if candidates is not None else None
                validate(result)
            except ValidationError as error:
                if parsed:
                    reason = "candidate_validation_rejected"
                else:
                    issues = error.errors(include_input=False, include_context=False, include_url=False)
                    reason = ("malformed_provider_response" if any(issue["type"] == "json_invalid" for issue in issues)
                              else "response_schema_rejected")
                    if targeted_feedback:
                        detail = _schema_diagnostics(issues, response_format)
                        if issues and reason == "response_schema_rejected":
                            field_path = _schema_diagnostics(issues[:1], response_format).split(" (", 1)[0]
            except DuplicateCandidates:
                reason = "duplicate_candidates"
                guidance = "Return distinct research questions without repetitions."
            except ScientificValidationError as error:
                if getattr(error, "structural", False):
                    reason = ("malformed_provider_response" if error.code == "malformed_provider_response"
                              else "response_schema_rejected")
                else:
                    reason = "candidate_validation_rejected" if comparison_generation else "scientific_validation_rejected"
                detail, guidance, field_path = error.code, error.guidance, error.field_path
                if on_contract_failure is not None:
                    on_contract_failure(error)
            except ValueError:
                reason = "candidate_validation_rejected"
            else:
                if deadline is not None and clock() >= deadline:
                    raise LLMTimeoutError(deadline_message)
                return result
        logger.warning("Structured response rejected task=%s reason=%s attempt=%d parsed_candidates=%s",
                       name, reason, attempt + 1, candidate_count)
        if targeted_feedback and detail:
            logger.warning("Structured validation task=%s attempt=%d details=%s", name, attempt + 1, detail)
        if on_validation_failure is not None:
            rule = detail if reason == "scientific_validation_rejected" else reason
            on_validation_failure(rule, field_path)
        validation_failures += 1
        delay = min(2 ** attempt, 8)
        if (attempt + 1 >= attempts or validation_failures > validation_retries
                or (deadline is not None and clock() + delay >= deadline)):
            raise ClaimResponseValidationError("The provider returned an invalid or unsupported structured response.",
                                               reason) from None
        correction = ("The previous response was incomplete. Return shorter JSON within the completion budget."
                      if reason == "truncated_response" else
                      "The previous response was invalid. Return the required schema and only supplied evidence references.")
        if targeted_feedback:
            correction = f"{correction} Validation issue: {detail or reason}."
            if guidance:
                correction = f"{correction} {guidance}"
        messages = messages[:2] + [{"role": "user", "content":
                                   correction}]
        if generation and request_token_estimate(generation_request(settings, messages, provider_format),
                                                  settings.groq_estimated_output_tokens) > generation_token_budget(settings):
            raise ClaimResponseValidationError("The provider returned invalid output and a correction exceeds the safe request token budget.",
                                               reason) from None
        sleep(delay)
