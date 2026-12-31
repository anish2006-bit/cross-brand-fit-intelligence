"""MongoDB integration with pooling, timeouts, redacted errors, and zero fake persistence."""

from __future__ import annotations

import hashlib
import logging
import ssl
import sys
import threading
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from fit_intel.security import redact_mongo_uri, sanitize_text

# Inject OS trust store ONLY on Windows BEFORE importing pymongo so strict TLS verification
# handles Windows/corporate/AV root CAs cleanly without RecursionError. On Linux (Docker/Render),
# pass `certifi.where()` explicitly to MongoClient without globally monkeypatching ssl.SSLContext.
_truststore = None
if sys.platform == "win32":
    try:
        import truststore as _truststore

        if ssl.SSLContext.__module__ == "ssl":
            _truststore.inject_into_ssl()
    except ImportError:
        _truststore = None

from pymongo import ASCENDING, MongoClient  # noqa: E402
from pymongo.errors import (  # noqa: E402
    ConfigurationError,
    ConnectionFailure,
    InvalidURI,
    OperationFailure,
    PyMongoError,
    ServerSelectionTimeoutError,
)

logger = logging.getLogger("fit_intel.db")

# Explicit allowlist of feedback fields persisted (privacy minimization: never store body measurements)
ALLOWED_FEEDBACK_FIELDS = {
    "source",
    "brand",
    "category",
    "recommended_size",
    "predicted_fit",
    "actual_fit",
    "comment",
}


def classify_mongo_error(exc: Exception) -> tuple[str, int | None]:
    """Classify a MongoDB/TLS/URI error into a safe category without exposing secrets or raw text."""
    code = getattr(exc, "code", None)
    code_int = int(code) if isinstance(code, int) else None
    msg = str(exc).lower()

    if "unsafe tls configuration" in msg:
        return "unsafe_tls_option", code_int
    if isinstance(exc, InvalidURI) or "invalid uri" in msg or "must be escaped" in msg:
        return "invalid_uri", code_int
    if isinstance(exc, OperationFailure) or "authentication failed" in msg or "bad auth" in msg or code_int in {18, 8000}:
        if code_int in {18, 8000} or "auth" in msg:
            return "auth_failed", code_int
        return "database_operation_failed", code_int
    if "certificate_verify_failed" in msg or "certificate verify failed" in msg:
        return "tls_certificate_verify_failed", code_int
    if "tlsv1_alert_internal_error" in msg or "ssl" in msg or "tls" in msg:
        return "tls_handshake_failed", code_int
    if "dnspython" in msg or "no module named 'dns'" in msg:
        return "missing_dnspython", code_int
    if "resolution lifetime" in msg or "dns" in msg or "srv" in msg or "nodename nor servname" in msg or "name or service not known" in msg:
        return "dns_srv_resolution_failed", code_int
    if "connection refused" in msg:
        return "connection_refused", code_int
    if isinstance(exc, ServerSelectionTimeoutError):
        return "server_selection_timeout", code_int
    if isinstance(exc, ConnectionFailure) and "timed out" in msg:
        return "network_timeout", code_int
    if isinstance(exc, ConfigurationError):
        return "configuration_error", code_int
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_uri_or_option", code_int
    return "unknown_mongo_error", code_int


class FeedbackStore:
    """PyMongo store for minimized user fit feedback with pooling & honest failure handling."""

    def __init__(
        self,
        uri: str,
        db_name: str,
        timeout_ms: int = 2000,
        connect_timeout_ms: int | None = None,
        socket_timeout_ms: int = 5000,
        max_pool_size: int = 20,
        min_pool_size: int = 0,
        max_idle_time_ms: int = 60000,
        app_name: str = "cross-brand-fit-intelligence",
    ) -> None:
        self._uri = (uri or "").strip()
        self.db_name = db_name
        self.timeout_ms = int(timeout_ms)
        self.connect_timeout_ms = int(connect_timeout_ms or timeout_ms)
        self.socket_timeout_ms = int(socket_timeout_ms)
        self.max_pool_size = max(1, int(max_pool_size))
        self.min_pool_size = max(0, int(min_pool_size))
        self.max_idle_time_ms = max(1000, int(max_idle_time_ms))
        self.app_name = app_name
        self._client: MongoClient | None = None
        self._ever_connected = False
        self._indexes_ensured = False
        self._fit_history_indexes_ensured = False
        self._lock = threading.Lock()

    @property
    def tls_mode(self) -> str:
        if not self.is_atlas:
            return "default_non_srv"
        return "truststore_os" if (sys.platform == "win32" and _truststore is not None) else "certifi"

    @property
    def has_surrounding_quotes(self) -> bool:
        return len(self._uri) >= 2 and self._uri[0] == self._uri[-1] and self._uri[0] in {"'", '"'}

    def _log_mongo_error(self, op: str, exc: Exception) -> None:
        category, code = classify_mongo_error(exc)
        logger.warning(
            "MongoDB %s failed (category=%s, error_type=%s, code=%s, target=%s, db=%s, tls_mode=%s, quoted_uri=%s)",
            op,
            category,
            type(exc).__name__,
            code if code is not None else "none",
            self.target_display,
            self.db_name,
            self.tls_mode,
            self.has_surrounding_quotes,
        )

    def _reset_unhealthy_client(self, exc: Exception) -> None:
        """Close and clear client if it has never connected or hit an auth/config/TLS error."""
        category, _ = classify_mongo_error(exc)
        permanent_ish = category in {
            "auth_failed",
            "configuration_error",
            "invalid_uri",
            "unsafe_tls_option",
            "tls_certificate_verify_failed",
            "tls_handshake_failed",
            "dns_srv_resolution_failed",
        }
        if not self._ever_connected or permanent_ish:
            self.close()

    def __repr__(self) -> str:
        return (
            f"FeedbackStore(uri={redact_mongo_uri(self._uri)!r}, "
            f"db_name={self.db_name!r}, max_pool_size={self.max_pool_size})"
        )

    @property
    def target_display(self) -> str:
        """Safe connection descriptor with credentials stripped."""
        return redact_mongo_uri(self._uri)

    @property
    def is_atlas(self) -> bool:
        return self._uri.strip().lower().startswith("mongodb+srv://")

    def _get_client(self) -> MongoClient:
        with self._lock:
            if self._client is None:
                options = {k.lower(): v.lower() for k, v in parse_qsl(urlsplit(self._uri).query)}
                if any(options.get(key) in {"true", "1"} for key in (
                    "tlsinsecure", "tlsallowinvalidcertificates", "tlsallowinvalidhostnames"
                )) or (self.is_atlas and any(options.get(k) == "false" for k in ("ssl", "tls"))):
                    raise PyMongoError("Unsafe TLS configuration")
                kwargs: dict[str, Any] = {
                    "serverSelectionTimeoutMS": self.timeout_ms,
                    "connectTimeoutMS": self.connect_timeout_ms,
                    "socketTimeoutMS": self.socket_timeout_ms,
                    "maxPoolSize": self.max_pool_size,
                    "minPoolSize": self.min_pool_size,
                    "maxIdleTimeMS": self.max_idle_time_ms,
                    "waitQueueTimeoutMS": self.timeout_ms,
                    "retryWrites": True,
                    "appname": self.app_name,
                }
                # Enforce strict TLS verification for Atlas SRV connections (NEVER disable SSL verification).
                # On Windows, truststore OS store was injected before importing pymongo.
                # On Linux (Docker/Render), pass certifi's CA bundle directly without global monkeypatching.
                if self.is_atlas:
                    kwargs["tls"] = True
                    if not (sys.platform == "win32" and _truststore is not None):
                        try:
                            import certifi

                            kwargs["tlsCAFile"] = certifi.where()
                        except ImportError:
                            pass
                self._client = MongoClient(self._uri, **kwargs)
            return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                finally:
                    self._client = None
                    self._ever_connected = False
                    self._indexes_ensured = False
                    self._fit_history_indexes_ensured = False

    def health(self) -> dict[str, Any]:
        if not self._uri:
            return {
                "connected": False,
                "database": self.db_name,
                "error": "MONGODB_URI is not configured",
            }
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            count = db["feedback"].count_documents({}, maxTimeMS=self.socket_timeout_ms)
            self._ever_connected = True
            return {
                "connected": True,
                "database": self.db_name,
                "feedback_count": int(count),
                "is_atlas": self.is_atlas,
            }
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("health check", exc)
            self._reset_unhealthy_client(exc)
            return {
                "connected": False,
                "database": self.db_name,
                "error": "Database unavailable",
            }

    def ensure_indexes(self) -> None:
        if self._indexes_ensured:
            return
        client = self._get_client()
        db = client[self.db_name]
        db["feedback"].create_index([("created_at", ASCENDING)])
        db["feedback"].create_index([("brand", ASCENDING), ("category", ASCENDING)])
        db["feedback"].create_index([("actual_fit", ASCENDING)])
        self._indexes_ensured = True

    def ensure_fit_history_indexes(self) -> None:
        if self._fit_history_indexes_ensured:
            return
        client = self._get_client()
        db = client[self.db_name]
        db["fit_history"].create_index([("session_hash", ASCENDING), ("created_at", ASCENDING)])
        self._fit_history_indexes_ensured = True

    @staticmethod
    def _hash_session_key(session_token: str) -> str:
        return hashlib.sha256(session_token.strip().encode("utf-8")).hexdigest()

    def save_fit_history(self, session_token: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist consented, session-isolated brand/size fit outcome (no raw body measurements/PII)."""
        if not self._uri or not self._uri.strip():
            raise RuntimeError("MongoDB unavailable, fit history not persisted")
        if not session_token or len(session_token.strip()) < 16:
            raise ValueError("Valid session token (>=16 chars) required for fit history.")
        if not payload.get("consent"):
            raise ValueError("Explicit consent is required to store fit history.")
        try:
            client = self._get_client()
            client.admin.command("ping")
            self.ensure_fit_history_indexes()
            db = client[self.db_name]
            doc = {
                "session_hash": self._hash_session_key(session_token),
                "created_at": datetime.now(UTC).isoformat(),
                "department": sanitize_text(payload.get("department", "women"), max_length=16).lower(),
                "brand": sanitize_text(payload.get("brand"), max_length=64),
                "category": sanitize_text(payload.get("category"), max_length=32).lower(),
                "size_label": sanitize_text(payload.get("size_label"), max_length=24),
                "actual_fit": sanitize_text(payload.get("actual_fit"), max_length=16).lower(),
            }
            res = db["fit_history"].insert_one(doc)
            return {"persisted": True, "id": str(res.inserted_id), "storage": "mongodb"}
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("fit_history write", exc)
            self._reset_unhealthy_client(exc)
            raise RuntimeError("MongoDB unavailable, fit history not persisted") from None

    def get_fit_history(self, session_token: str, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve session-isolated fit history rows (never leaks other sessions or raw hashes)."""
        if not self._uri or not self._uri.strip():
            raise RuntimeError("MongoDB unavailable")
        if not session_token or len(session_token.strip()) < 16:
            raise ValueError("Valid session token (>=16 chars) required for fit history.")
        safe_limit = max(1, min(int(limit), 50))
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            rows = list(
                db["fit_history"]
                .find(
                    {"session_hash": self._hash_session_key(session_token)},
                    {
                        "_id": 0,
                        "session_hash": 0,
                    },
                )
                .sort("created_at", -1)
                .limit(safe_limit)
            )
            return rows
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("fit_history read", exc)
            self._reset_unhealthy_client(exc)
            raise RuntimeError("MongoDB unavailable") from None

    def save_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist minimized feedback document. Raises RuntimeError if MongoDB is unavailable."""
        if not self._uri or not self._uri.strip():
            raise RuntimeError("MongoDB unavailable, feedback not persisted")
        try:
            client = self._get_client()
            client.admin.command("ping")
            self.ensure_indexes()
            db = client[self.db_name]
            # Strictly persist only minimized allowlisted fields (no body measurements, IPs, or PII)
            doc = {
                "created_at": datetime.now(UTC).isoformat(),
                "source": sanitize_text(payload.get("source", "api"), max_length=32) or "api",
                "brand": sanitize_text(payload.get("brand"), max_length=64) or None,
                "category": sanitize_text(payload.get("category"), max_length=64) or None,
                "recommended_size": sanitize_text(payload.get("recommended_size"), max_length=24) or None,
                "predicted_fit": payload.get("predicted_fit"),
                "actual_fit": payload.get("actual_fit"),
                "comment": sanitize_text(payload.get("comment", ""), max_length=500),
            }
            res = db["feedback"].insert_one(doc)
            return {"persisted": True, "id": str(res.inserted_id), "storage": "mongodb"}
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("feedback write", exc)
            self._reset_unhealthy_client(exc)
            raise RuntimeError("MongoDB unavailable, feedback not persisted") from None

    def get_feedback_summary(self) -> dict[str, Any]:
        """Return aggregated feedback counts only (no individual rows, comments, or timestamps)."""
        if not self._uri or not self._uri.strip():
            raise RuntimeError("MongoDB unavailable")
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            col = db["feedback"]
            total = int(col.count_documents({}, maxTimeMS=self.socket_timeout_ms))
            by_fit = {"small": 0, "fit": 0, "large": 0}
            for row in col.aggregate(
                [{"$group": {"_id": "$actual_fit", "count": {"$sum": 1}}}],
                maxTimeMS=self.socket_timeout_ms,
            ):
                key = str(row.get("_id", "")).lower()
                if key in by_fit:
                    by_fit[key] = int(row["count"])
            by_brand = [
                {"brand": str(r["_id"] or "unspecified"), "count": int(r["count"])}
                for r in col.aggregate(
                    [
                        {"$group": {"_id": "$brand", "count": {"$sum": 1}}},
                        {"$sort": {"count": -1}},
                        {"$limit": 15},
                    ],
                    maxTimeMS=self.socket_timeout_ms,
                )
            ]
            return {
                "total_count": total,
                "actual_fit_counts": by_fit,
                "top_brands": by_brand,
            }
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("feedback summary", exc)
            self._reset_unhealthy_client(exc)
            raise RuntimeError("MongoDB unavailable") from None

    def list_recent_feedback(self, limit: int = 20) -> list[dict[str, Any]]:
        """Admin-only retrieval of minimized recent feedback rows (no raw comments/measurements)."""
        if not self._uri or not self._uri.strip():
            raise RuntimeError("MongoDB unavailable")
        safe_limit = max(1, min(int(limit), 100))
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            rows = list(
                db["feedback"]
                .find(
                    {},
                    {
                        "_id": 0,
                        "brand": 1,
                        "category": 1,
                        "recommended_size": 1,
                        "predicted_fit": 1,
                        "actual_fit": 1,
                        "source": 1,
                        "created_at": 1,
                    },
                )
                .sort("created_at", -1)
                .limit(safe_limit)
            )
            return rows
        except (PyMongoError, ValueError, TypeError) as exc:
            self._log_mongo_error("feedback read", exc)
            self._reset_unhealthy_client(exc)
            raise RuntimeError("MongoDB unavailable") from None
