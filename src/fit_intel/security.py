"""Security, redaction, and lightweight rate-limiting utilities."""

from __future__ import annotations

import hmac
import logging
import re
import threading
import time
from collections import defaultdict, deque

_MONGO_URI_RE = re.compile(r"(mongodb(?:\+srv)?://)([^@\s]+@)?([^\s/?#]+)", re.IGNORECASE)
_SECRET_KV_RE = re.compile(
    r"((?:password|passwd|pwd|secret|token|authorization|api[_-]?key|mongodb_uri)[\'\"]?\s*[:=]\s*[\'\"]?)([^\s,;'\"]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def redact_sensitive_text(text: str) -> str:
    """Redact credentials, MongoDB URIs, and bearer tokens from log/error strings."""
    if not text:
        return ""
    out = re.sub(r"mongodb(?:\+srv)?://\S+", "[redacted MongoDB URI]", text, flags=re.I)
    out = _BEARER_RE.sub(r"\1***", out)
    out = _SECRET_KV_RE.sub(r"\1***", out)
    return out


def redact_mongo_uri(uri: str) -> str:
    """Return a safe display string for a MongoDB URI without username/password/query params."""
    if not uri:
        return "<unset>"
    m = _MONGO_URI_RE.match(uri.strip())
    if not m:
        return "<invalid-uri>"
    scheme = m.group(1)
    host = m.group(3)
    return f"{scheme}***@{host}" if m.group(2) else f"{scheme}{host}"


def sanitize_text(value: str | None, max_length: int = 500) -> str:
    """Strip control characters and trim whitespace to a safe bounded length."""
    if value is None:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", str(value)).strip()
    return cleaned[:max_length]


def verify_admin_token(provided: str | None, expected: str) -> bool:
    """Constant-time verification for admin bearer/header token."""
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts credentials and connection URIs from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
                # Preserve the argument structure required by Uvicorn's AccessFormatter.
                client, method, path, version, status = record.args
                record.args = (client, method, path.partition("?")[0], version, status)
                return True
            if record.exc_info:
                record.exc_text = redact_sensitive_text(
                    logging.Formatter().formatException(record.exc_info)
                )
            msg = record.getMessage()
            redacted = redact_sensitive_text(msg)
            if redacted != msg:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def configure_safe_logging(level: str = "INFO") -> None:
    """Install SensitiveDataFilter on root and app loggers."""
    filt = SensitiveDataFilter()
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(f, SensitiveDataFilter) for f in root.filters):
        root.addFilter(filt)
    for handler in root.handlers:
        if not any(isinstance(f, SensitiveDataFilter) for f in handler.filters):
            handler.addFilter(filt)
    for name in ("fit_intel", "fit_intel.db", "api", "api.main", "uvicorn", "uvicorn.error", "uvicorn.access", "pymongo"):
        logger = logging.getLogger(name)
        if not any(isinstance(f, SensitiveDataFilter) for f in logger.filters):
            logger.addFilter(filt)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (ts - dq[0])) + 1)
                return False, retry_after
            dq.append(ts)
            # Opportunistically prune empty/stale keys if map grows large
            if len(self._hits) > 4096:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
