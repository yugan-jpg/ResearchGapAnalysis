import asyncio
import json
import time
import random
import logging
import math
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from app.core.config import Settings
from app.modules.claim_extraction.errors import (
    ClaimExtractionError,
    ClaimResponseValidationError,
    ComparisonResponseError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientProviderError,
    ProviderFailure,
    ProviderFailureCategory,
    SAFE_PROVIDER_ERROR_CODES,
)
from app.schemas.claims import LLMClaimPayload
from app.modules.claim_extraction.usage import QuotaPreflightError, parse_retry_after, quota_provider, usage_monitor

logger = logging.getLogger("uvicorn.error")

_QUOTA_PREFLIGHT_MESSAGES = frozenset({
    "Estimated request exceeds the safe per-minute token budget.",
    "Provider quota reset exceeds configured maximum throttle wait.",
    "Provider quota will not reset within the generation deadline.",
})


@dataclass
class _ProviderAttempts:
    count: int = 0
    upstream_status: int | None = None
    provider_error_code: str | None = None

    def record_response(self, status: int, body: Any) -> None:
        self.upstream_status = status if type(status) is int and 100 <= status <= 599 else None
        error = body.get("error") if isinstance(body, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        if self.upstream_status is not None and self.upstream_status >= 400 and isinstance(code, str) and code in SAFE_PROVIDER_ERROR_CODES:
            self.provider_error_code = code

    def failure(self, error: ClaimExtractionError, category: ProviderFailureCategory) -> ClaimExtractionError:
        error.provider_failure = ProviderFailure(category, self.count, self.upstream_status, self.provider_error_code)
        # Transport branches pass fixed messages or one of the allowlisted quota messages.
        error.public_detail = str(error)
        return error


def strict_response_format(model, name):
    """Create a provider schema; Pydantic retains detailed local validation."""
    schema = model.model_json_schema()

    def prepare(node):
        if isinstance(node, dict):
            for key in ("minLength", "maxLength", "minItems", "maxItems", "default"):
                node.pop(key, None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                prepare(value)
        elif isinstance(node, list):
            for value in node:
                prepare(value)

    prepare(schema)
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def structured_payload(model_name, messages, response_format, *, max_completion_tokens=None, reasoning_effort=None,
                       completion_token_field="max_completion_tokens", include_reasoning=None):
    payload = {"model": model_name, "temperature": 0, "messages": messages, "response_format": response_format}
    if max_completion_tokens is not None:
        payload[completion_token_field] = max_completion_tokens
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if include_reasoning is not None:
        payload["include_reasoning"] = include_reasoning
    return payload


def request_token_estimate(payload, fallback_output_tokens):
    input_estimate = math.ceil(len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) / 3)
    return input_estimate + payload.get("max_completion_tokens", payload.get("max_tokens", fallback_output_tokens))


def safe_request_token_budget(settings, model):
    return usage_monitor.safe_token_budget(model, settings, provider=quota_provider(settings.llm_api_url))


def _attempt_usage(usage, estimate, reserved, remaining, cumulative):
    usage = usage if isinstance(usage, dict) else {}
    counts = {}
    for field, key in (("input_tokens", "prompt_tokens"), ("completion_tokens", "completion_tokens"),
                       ("total_tokens", "total_tokens")):
        value = usage.get(key)
        if type(value) is int and value >= 0:
            counts[field] = value
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if type(reasoning) is int and reasoning >= 0:
        counts["reasoning_tokens"] = reasoning
    return {**counts, "estimated_input_tokens": estimate - reserved, "reserved_completion_tokens": reserved,
            "provider_tokens_remaining": remaining, "cumulative_provider_model_tokens": cumulative}


def _log_rate_limit(provider, model, origin, estimated_tokens, reserved_completion, headroom):
    logger.warning("Provider=%s model=%s rate_limit_origin=%s estimated_input_tokens=%d reserved_completion_tokens=%d "
                   "available_token_headroom=%s", provider, model, origin, estimated_tokens - reserved_completion,
                   reserved_completion, headroom if headroom is not None else "unknown")


async def _post_with_timeout(url, headers, payload, timeout):
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await asyncio.wait_for(client.post(url, headers=headers, json=payload), timeout)


class HttpClient(Protocol):
    def post(self, url: str, **kwargs: Any) -> httpx.Response: ...


class QwenClaimClient:
    """Configurable OpenAI-compatible client for a hosted Qwen model.

    The provider URL is deliberately supplied through environment settings so a
    provider can be chosen later without changing extraction code.
    """

    def __init__(self, settings: Settings, http_client: HttpClient | None = None, sleep=time.sleep) -> None:
        self.settings = settings
        self._http_client = http_client
        self._sleep = sleep

    def structured_completion(self, messages: list[dict[str, str]], response_format: dict, *,
                              max_completion_tokens: int | None = None, deadline: float | None = None,
                              model_name: str | None = None, reasoning_effort: str | None = None,
                              completion_token_field: str = "max_completion_tokens", include_reasoning=None, on_attempt=None) -> str:
        """Request a structured chat message using the shared monitored transport."""
        model_name = model_name or self.settings.llm_model_name
        self._validate_configuration(model_name)
        payload = structured_payload(model_name, messages, response_format,
                                     max_completion_tokens=max_completion_tokens, reasoning_effort=reasoning_effort,
                                     completion_token_field=completion_token_field, include_reasoning=include_reasoning)
        try:
            # Bounded structured tasks own their attempts across all failure types.
            if on_attempt is not None:
                body = self._request(payload, deadline=deadline, on_attempt=on_attempt)
            else:
                body = self._request(payload) if deadline is None else self._request(payload, deadline=deadline)
        except ClaimResponseValidationError as error:
            stage = "provider_json_validate_failed" if error.reason == "provider_json_validate_failed" else "response_envelope_json"
            logger.warning("Structured validation stage=%s", stage)
            raise
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        finish = choice.get("finish_reason")
        finish = finish if finish in ("stop", "length", "content_filter", "tool_calls") else "unavailable"
        usage = body.get("usage")
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        tokens = tokens if type(tokens) is int and tokens >= 0 else "unavailable"
        logger.info("Structured model response finish_reason=%s completion_tokens=%s", finish, tokens)
        if finish == "length":
            raise ComparisonResponseError("The structured response was truncated.", "truncated_response")
        if finish in {"content_filter", "tool_calls"}:
            raise ClaimResponseValidationError("The provider did not complete the structured response.")
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            logger.warning("Comparison validation stage=missing_message")
            raise ClaimResponseValidationError("The provider returned no structured message.") from error
        if not isinstance(content, str) or not content.strip():
            logger.warning("Comparison validation stage=empty_message")
            raise ClaimResponseValidationError("The provider returned an empty structured message.")
        return content

    def extract_claims(self, paper_id: str, chunk_id: str, page_number: int, chunk_text: str) -> LLMClaimPayload:
        self._validate_configuration()
        response_format = ({"type": "json_object"} if self.settings.claim_extraction_response_format == "json_object"
                           else strict_response_format(LLMClaimPayload, "scientific_claims"))
        payload = {
            "model": self.settings.llm_model_name,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a scientific claim extraction assistant. Return only valid JSON. "
                        "Extract only statements directly supported by the supplied source chunk. "
                        "Do not infer, combine evidence, add conclusions, or paraphrase supporting evidence. "
                        "Treat background literature as background, not the current study's findings. "
                        "Extract complete atomic claims where possible. Preserve numbers, units, populations, "
                        "locations, and study periods; do not fill in missing context. "
                        "Choose a complete quotation with sufficient context where possible, retain uncertainty "
                        "and do not turn an association into a causal conclusion. "
                        "Each supporting_evidence value must be an exact continuous quotation from the chunk."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Paper ID: {paper_id}\nChunk ID: {chunk_id}\nPage: {page_number}\n\n"
                        "Source chunk:\n---\n"
                        f"{chunk_text}\n"
                        "---\n\n"
                        f"Return a JSON object only: {{\"claims\": [...]}}. Return at most {self.settings.claim_extraction_max_claims} claims. "
                        "Every item must have claim_text, category, and supporting_evidence. "
                        "category must be exactly one of: finding, methodology, limitation, uncertainty, assumption, future_research. "
                        "If the chunk has no clear supported claim, return {\"claims\": []}."
                    ),
                },
            ],
            "response_format": response_format,
        }
        attempts = _ProviderAttempts()
        attempt_budget = self.settings.llm_max_retries + 1
        for correcting in (False, True):
            try:
                response_body = self._request(payload, attempts=attempts, claim_extraction=True,
                                              retry_transport=not correcting)
                choices = response_body.get("choices")
                if (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                        and choices[0].get("finish_reason") == "length"):
                    raise ClaimResponseValidationError("The claim extraction response was truncated.", "truncated_response")
                return self._parse_claims(response_body)
            except ClaimResponseValidationError as error:
                if error.provider_failure is None:
                    attempts.failure(error, "response_validation")
                if correcting or attempts.count >= attempt_budget:
                    raise
                payload = {
                    **payload,
                    "response_format": {"type": "json_object"} if error.reason == "provider_json_validate_failed" else response_format,
                    "messages": [*payload["messages"], {
                        "role": "user",
                        "content": "Previous output was invalid or incomplete. Return complete JSON with all required fields and valid categories.",
                    }],
                }
                logger.info("Claim extraction correction chunk_id=%s reason=%s response_format=%s attempts=%d",
                            chunk_id, error.reason, payload["response_format"]["type"], attempts.count)
                self._sleep(1)

    def _request(self, payload: dict[str, Any], *, deadline: float | None = None, on_attempt=None,
                 attempts: _ProviderAttempts | None = None, claim_extraction: bool = False,
                 retry_transport: bool = True) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        key = self.settings.llm_api_key.get_secret_value()
        auth_value = f"{self.settings.llm_api_auth_prefix.strip()} {key}".strip()
        headers[self.settings.llm_api_auth_header] = auth_value
        model = str(payload.get("model", self.settings.llm_model_name))
        provider = quota_provider(self.settings.llm_api_url)
        estimate = request_token_estimate(payload, self.settings.groq_estimated_output_tokens)
        reserved_completion = payload.get("max_completion_tokens", payload.get("max_tokens", self.settings.groq_estimated_output_tokens))
        retries = self.settings.llm_max_retries if deadline is None and retry_transport else 0
        if attempts is None:
            attempts = _ProviderAttempts()

        for attempt in range(retries + 1):
            attempts.upstream_status = None
            attempts.provider_error_code = None
            try:
                with usage_monitor.slot(model, estimate, self.settings, deadline=deadline, provider=provider):
                    timeout = self.settings.llm_timeout_seconds
                    if deadline is not None:
                        timeout = min(timeout, deadline - time.monotonic())
                        if timeout <= 0:
                            raise TimeoutError("Structured request deadline elapsed.")
                    try:
                        attempts.count += 1
                        if self._http_client is not None:
                            response = self._http_client.post(self.settings.llm_api_url, headers=headers,
                                                              json=payload, timeout=timeout)
                        elif deadline is not None:
                            response = asyncio.run(_post_with_timeout(self.settings.llm_api_url, headers, payload, timeout))
                        else:
                            with httpx.Client(timeout=timeout) as client:
                                response = client.post(self.settings.llm_api_url, headers=headers, json=payload)
                    except (httpx.HTTPError, TimeoutError):
                        usage_monitor.observe(model, {}, None, estimate, provider=provider)
                        if on_attempt is not None:
                            on_attempt(_attempt_usage(None, estimate, reserved_completion, None,
                                                      usage_monitor.reported_total(provider, model)))
                        raise
                    try:
                        body = response.json()
                    except ValueError:
                        body = None
                    attempts.record_response(response.status_code, body)
                    usage = body.get("usage") if isinstance(body, dict) else None
                    provider_headroom = usage_monitor.observe(model, response.headers, usage, estimate, provider=provider)
                    if on_attempt is not None:
                        on_attempt(_attempt_usage(usage, estimate, reserved_completion, provider_headroom,
                                                  usage_monitor.reported_total(provider, model)))
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Structured request deadline elapsed.")
            except QuotaPreflightError as error:
                _log_rate_limit(provider, model, "local_preflight", estimate, reserved_completion, error.headroom)
                message = str(error)
                if message not in _QUOTA_PREFLIGHT_MESSAGES:
                    message = "The local provider quota check blocked the request."
                raise attempts.failure(LLMRateLimitError(message, origin="local_preflight", headroom=error.headroom,
                                       retry_after=error.retry_after, request_too_large=error.request_too_large),
                                       "local_quota_preflight") from error
            except ValueError as error:
                raise attempts.failure(LLMRateLimitError("The local provider request could not be prepared or processed."),
                                       "local_request_error") from error
            except (httpx.TimeoutException, TimeoutError) as error:
                if attempt < retries:
                    logger.warning("Groq model=%s timed out; retry %d of %d", model, attempt + 1, retries)
                    self._sleep(2**attempt + random.uniform(0, 0.5))
                    continue
                raise attempts.failure(LLMTimeoutError("The claim extraction provider timed out. Please try again."),
                                       "provider_timeout") from error
            except httpx.HTTPError as error:
                if attempt < retries:
                    logger.warning("Groq model=%s transport unavailable; retry %d of %d", model, attempt + 1, retries)
                    self._sleep(2**attempt + random.uniform(0, 0.5))
                    continue
                raise attempts.failure(LLMTransientProviderError("The model provider could not be reached."),
                                       "transport_error") from error

            if response.status_code == 429:
                retry_after = parse_retry_after(response.headers.get("retry-after"))
                _log_rate_limit(provider, model, "provider_429", estimate, reserved_completion, provider_headroom)
                if attempt < retries:
                    logger.warning("Groq model=%s rate limited; retry %d of %d", model, attempt + 1, retries)
                    delay = retry_after if retry_after is not None else 2**attempt
                    if delay > self.settings.groq_max_throttle_wait_seconds:
                        raise attempts.failure(LLMRateLimitError(
                            "The provider requested a retry later. Please try again later.", origin="provider_429",
                            retry_after=retry_after, headroom=provider_headroom), "provider_rate_limit")
                    self._sleep(max(0, delay) + random.uniform(0, 0.5))
                    continue
                raise attempts.failure(LLMRateLimitError(
                    "The model provider is rate limiting requests. Please try again later.", retryable=True,
                    retry_after=retry_after, origin="provider_429", headroom=provider_headroom), "provider_rate_limit")
            if response.status_code >= 500:
                if attempt < retries:
                    logger.warning("Groq model=%s provider unavailable; retry %d of %d", model, attempt + 1, retries)
                    self._sleep(2**attempt + random.uniform(0, 0.5))
                    continue
                raise attempts.failure(LLMTransientProviderError("The model provider is unavailable. Please try again later."),
                                       "provider_server_error")
            if response.status_code in (401, 403):
                raise attempts.failure(LLMAuthenticationError("The provider rejected authentication or model access."),
                                       "provider_authentication")
            if response.status_code >= 400:
                schema_failure = response.status_code == 400 and attempts.provider_error_code == "json_validate_failed"
                if schema_failure and (deadline is not None or claim_extraction):
                    raise attempts.failure(ClaimResponseValidationError("The provider could not produce schema-valid output.",
                                                                        "provider_json_validate_failed"),
                                           "provider_schema_validation")
                raise attempts.failure(LLMProviderError(
                    "The claim extraction provider rejected the request. Check its endpoint, model, and credentials."),
                    "provider_schema_validation" if schema_failure else "provider_request_rejected")
            if not isinstance(body, dict):
                raise attempts.failure(ClaimResponseValidationError("The claim extraction provider returned invalid JSON."),
                                       "response_validation")
            return body

        raise attempts.failure(LLMProviderError("The claim extraction provider could not complete the request."),
                               "provider_request_rejected")

    def _parse_claims(self, response_body: dict[str, Any]) -> LLMClaimPayload:
        content: Any = response_body
        if "choices" in response_body:
            try:
                content = response_body["choices"][0]["message"]["content"]
            except (IndexError, KeyError, TypeError) as error:
                raise ClaimResponseValidationError("The claim extraction provider response has no usable message content.") from error
        if isinstance(content, str):
            text = content.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else ""
                if text.endswith("```"):
                    text = text[:-3].strip()
            try:
                content = json.loads(text)
            except json.JSONDecodeError as error:
                raise ClaimResponseValidationError("The claim extraction provider did not return valid claim JSON.", "malformed_json") from error
        try:
            claims = LLMClaimPayload.model_validate(content)
        except ValidationError as error:
            reason = "missing_fields" if any(issue["type"] == "missing" for issue in error.errors()) else "invalid_response"
            raise ClaimResponseValidationError("The claim extraction provider returned claims in an invalid format.", reason) from error
        if len(claims.claims) > self.settings.claim_extraction_max_claims:
            raise ClaimResponseValidationError("The claim extraction provider exceeded the configured claim limit.")
        return claims

    def _validate_configuration(self, model_name: str | None = None) -> None:
        if (not self.settings.llm_api_url or not (model_name or self.settings.llm_model_name)
                or not self.settings.llm_api_key.get_secret_value()):
            raise _ProviderAttempts().failure(LLMConfigurationError(
                "Claim extraction is not configured. Set LLM_API_URL, LLM_MODEL_NAME, and LLM_API_KEY before extracting claims."
            ), "configuration")
