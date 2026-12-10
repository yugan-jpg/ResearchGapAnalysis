"""In-process usage accounting and throttling by provider and model."""
from collections import defaultdict, deque
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
import logging
import math
import re
import threading
import time
from urllib.parse import urlsplit

logger = logging.getLogger("uvicorn.error")


def quota_provider(url: str) -> str:
    """Group requests by host and port, without recording credentials or paths."""
    try:
        endpoint = urlsplit(url)
        if endpoint.hostname:
            port = endpoint.port
            if (endpoint.scheme, port) in {("https", 443), ("http", 80)}:
                port = None
            return f"{endpoint.hostname}:{port}" if port else endpoint.hostname
    except ValueError:
        pass
    return "unconfigured"


def parse_duration(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        pass
    matches = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|h|m|s)", value))
    if not matches or "".join(m.group(0) for m in matches) != value.strip():
        return None
    scale = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    seconds = sum(float(m.group(1)) * scale[m.group(2)] for m in matches)
    return seconds if math.isfinite(seconds) else None


def parse_retry_after(value: str | None) -> float | None:
    if (seconds := parse_duration(value)) is not None or not value:
        return seconds
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return None


class QuotaPreflightError(ValueError):
    """A quota rejection before any provider request, with optional token headroom."""

    def __init__(self, message: str, headroom: int | None, *, request_too_large=False, retry_after=None):
        super().__init__(message)
        self.headroom = headroom
        self.request_too_large = request_too_large
        self.retry_after = retry_after


def _token_limit(model, settings, provider_limit=None):
    configured = settings.verifier_tokens_per_minute if model == settings.verifier_model_name else settings.llm_tokens_per_minute
    return min(configured or provider_limit, provider_limit) if provider_limit else configured


def _token_headroom(state, limit, fraction, now):
    known = []
    if limit:
        rolling_tokens = sum(tokens for observed, tokens in state["events"] if now - observed < 60)
        known.append(math.floor(limit * fraction) - rolling_tokens)
    remaining = state.get("remaining_tokens")
    if remaining is not None and now < state.get("token_reset_at", 0):
        margin = (state.get("token_limit") or 0) * (1 - fraction)
        known.append(math.floor(remaining - margin))
    return max(0, min(known)) if known else None


class UsageMonitor:
    """One serialized request per provider and model per process."""

    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self.clock, self.sleep = clock, sleep
        self._guard = threading.Lock()
        self._locks = defaultdict(threading.Lock)
        self._state = {}

    def reported_total(self, provider, model):
        """Read the cumulative total while the caller owns this provider/model slot."""
        return self._state.get((provider, model), {}).get("reported_tokens")

    def safe_token_budget(self, model, settings, *, provider):
        """Read the fresh-window budget for a bounded request, regardless of current usage."""
        provider_limit = self._state.get((provider, model), {}).get("token_limit")
        limit = _token_limit(model, settings, provider_limit)
        return math.floor(limit * settings.groq_rate_safety_fraction) if limit else None

    @contextmanager
    def _model_lock(self, key, deadline):
        with self._guard:
            lock = self._locks[key]
        if deadline is None:
            lock.acquire()
        elif not lock.acquire(timeout=max(0.0, deadline - self.clock())):
            raise TimeoutError("The generation deadline expired while waiting for the model.")
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def slot(self, model, estimated_tokens, settings, *, deadline=None, provider="unconfigured"):
        key = (provider, model)
        with self._model_lock(key, deadline):
            state = self._state.setdefault(key, {"events": deque(), "requests": 0, "reported_tokens": 0, "estimated_tokens": 0})
            limit = _token_limit(model, settings, state.get("token_limit") if deadline is not None else None)
            rpm = settings.verifier_requests_per_minute if model == settings.verifier_model_name else settings.llm_requests_per_minute
            fraction = settings.groq_rate_safety_fraction
            if limit and estimated_tokens > limit * fraction:
                raise QuotaPreflightError("Estimated request exceeds the safe per-minute token budget.",
                                          _token_headroom(state, limit, fraction, self.clock()), request_too_large=True)
            waited = 0.0
            while True:
                now = self.clock()
                if deadline is not None and now >= deadline:
                    raise TimeoutError("The generation deadline expired before dispatch.")
                while state["events"] and now - state["events"][0][0] >= 60:
                    state["events"].popleft()
                delays = []
                total = sum(event[1] for event in state["events"])
                if state["events"] and ((limit and total + estimated_tokens > limit * fraction) or
                                        (rpm and len(state["events"]) >= max(1, int(rpm * fraction)))):
                    delays.append(max(0, 60 - (now - state["events"][0][0])))
                remaining = state.get("remaining_tokens")
                reset_at = state.get("token_reset_at", 0)
                margin = (state.get("token_limit") or 0) * (1 - fraction)
                if remaining is not None and now < reset_at and remaining < estimated_tokens + margin:
                    delays.append(reset_at - now)
                if state.get("remaining_requests") == 0 and now < state.get("request_reset_at", 0):
                    delays.append(state["request_reset_at"] - now)
                if now < state.get("retry_after_at", 0):
                    delays.append(state["retry_after_at"] - now)
                if not delays:
                    break
                delay = max(delays)
                if waited + delay > settings.groq_max_throttle_wait_seconds:
                    raise QuotaPreflightError("Provider quota reset exceeds configured maximum throttle wait.",
                                              _token_headroom(state, limit, fraction, now), retry_after=delay)
                if deadline is not None and now + delay >= deadline:
                    raise QuotaPreflightError("Provider quota will not reset within the generation deadline.",
                                              _token_headroom(state, limit, fraction, now), retry_after=delay)
                logger.warning("Provider=%s model=%s throttling for %.1fs; local estimate=%s tokens",
                               provider, model, delay, estimated_tokens)
                self.sleep(delay)
                waited += delay
            yield

    def observe(self, model, headers, usage, estimated_tokens, *, provider="unconfigured") -> int | None:
        state = self._state.setdefault((provider, model), {"events": deque(), "requests": 0,
                                                          "reported_tokens": 0, "estimated_tokens": 0})
        actual = usage.get("total_tokens") if isinstance(usage, dict) else None
        reported = type(actual) is int and actual >= 0
        used = actual if reported else estimated_tokens
        state["requests"] += 1
        state["reported_tokens" if reported else "estimated_tokens"] += used
        state["events"].append((self.clock(), used))
        def integer(name):
            try:
                return int(headers.get(name))
            except (ValueError, TypeError):
                return None
        remaining_requests = integer("x-ratelimit-remaining-requests")
        remaining_tokens = integer("x-ratelimit-remaining-tokens")
        total_requests = integer("x-ratelimit-limit-requests")
        total_tokens = integer("x-ratelimit-limit-tokens")
        reset_requests = parse_duration(headers.get("x-ratelimit-reset-requests"))
        reset_tokens = parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if remaining_tokens is not None and reset_tokens is not None:
            state["remaining_tokens"] = remaining_tokens
            state["token_reset_at"] = self.clock() + reset_tokens
        if total_tokens and total_tokens > 0:
            state["token_limit"] = total_tokens
        if remaining_requests is not None and reset_requests is not None:
            state["remaining_requests"] = remaining_requests
            state["request_reset_at"] = self.clock() + reset_requests
        retry_after = parse_retry_after(headers.get("retry-after"))
        if retry_after is not None:
            state["retry_after_at"] = self.clock() + retry_after
        logger.info(
            "Provider=%s model=%s local_requests=%d provider_reported_tokens=%d locally_estimated_tokens=%d "
            "provider_requests_remaining=%s provider_tokens_remaining=%s request_reset=%s token_reset=%s",
            provider, model, state["requests"], state["reported_tokens"], state["estimated_tokens"],
            remaining_requests, remaining_tokens, reset_requests, reset_tokens,
        )
        for label, remaining, total in (("requests", remaining_requests, total_requests),
                                        ("tokens", remaining_tokens, total_tokens)):
            if total and remaining is not None:
                percent = 100 * (1 - remaining / total)
                if percent >= 80:
                    logger.warning("Provider=%s model=%s %s quota %.0f%% consumed%s", provider, model, label, percent,
                                   " (90% threshold)" if percent >= 90 else " (80% threshold)")
        return remaining_tokens if remaining_tokens is not None and remaining_tokens >= 0 else None


usage_monitor = UsageMonitor()
