from dataclasses import dataclass
from typing import Literal


ProviderFailureCategory = Literal[
    "configuration", "local_quota_preflight", "local_request_error", "provider_timeout", "transport_error",
    "provider_rate_limit", "provider_server_error", "provider_authentication", "provider_schema_validation",
    "provider_request_rejected", "response_validation",
]

SAFE_PROVIDER_ERROR_CODES = frozenset({
    "json_validate_failed", "invalid_api_key", "invalid_request_error", "context_length_exceeded",
    "request_too_large", "unsupported_response_format", "model_not_found", "model_decommissioned",
    "model_terms_required", "model_permission_blocked_org", "model_permission_blocked_project",
    "rate_limit_exceeded", "insufficient_quota", "service_unavailable", "internal_server_error", "server_error",
})


@dataclass(frozen=True)
class ProviderFailure:
    """Sanitized metadata for the terminal outcome of one provider operation."""

    failure_category: ProviderFailureCategory
    attempt_count: int
    upstream_status: int | None = None
    provider_error_code: str | None = None


class ClaimExtractionError(Exception):
    """Base error for scientific claim extraction."""

    provider_failure: ProviderFailure | None = None
    chunk_failure: dict[str, str | int | None] | None = None
    public_detail: str | None = None


class LLMConfigurationError(ClaimExtractionError):
    """The hosted LLM provider settings are incomplete."""


class LLMTimeoutError(ClaimExtractionError):
    """The hosted LLM provider did not respond in time."""


class LLMRateLimitError(ClaimExtractionError):
    """The hosted LLM provider rejected the request due to rate limiting."""

    def __init__(self, message: str, *, retryable: bool = False, retry_after: float | None = None,
                 origin: Literal["local_preflight", "provider_429"] | None = None, headroom: int | None = None,
                 request_too_large: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.origin = origin
        self.headroom = headroom
        self.request_too_large = request_too_large


class LLMProviderError(ClaimExtractionError):
    """The hosted LLM provider returned an unavailable or invalid response."""


class LLMTransientProviderError(LLMProviderError):
    """A transport failure or provider 5xx response that can be retried."""


class LLMAuthenticationError(LLMProviderError):
    """The provider rejected authentication or model access."""


class ClaimResponseValidationError(ClaimExtractionError):
    """The LLM response could not be parsed into the required claim schema."""

    def __init__(self, message: str, reason: str = "malformed_response"):
        super().__init__(message)
        self.reason = reason


class ComparisonResponseError(ClaimResponseValidationError):
    """A comparison failed a named, sanitized validation check."""

    def __init__(self, message: str, reason: str):
        super().__init__(message, reason)


class EvidenceVerificationError(ClaimExtractionError):
    """A claim's purported supporting passage is absent from its source chunk."""


class ClaimStorageError(ClaimExtractionError):
    """MongoDB could not safely persist claim extraction results."""


class PaperNotFoundError(ClaimExtractionError):
    """The selected paper does not exist in MongoDB."""
