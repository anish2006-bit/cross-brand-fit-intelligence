"""MongoDB integration with graceful failure handling and zero fake persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.errors import PyMongoError


class FeedbackStore:
    """PyMongo store for user fit feedback & minimal prediction logs."""

    def __init__(self, uri: str, db_name: str, timeout_ms: int = 2000) -> None:
        self.uri = uri
        self.db_name = db_name
        self.timeout_ms = timeout_ms
        self._client: MongoClient | None = None

    def _get_client(self) -> MongoClient:
        if self._client is None:
            self._client = MongoClient(
                self.uri,
                serverSelectionTimeoutMS=self.timeout_ms,
                connectTimeoutMS=self.timeout_ms,
            )
        return self._client

    def health(self) -> dict[str, Any]:
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            count = db["feedback"].count_documents({})
            return {"connected": True, "database": self.db_name, "feedback_count": int(count)}
        except PyMongoError:
            return {"connected": False, "database": self.db_name, "error": "Database unavailable"}

    def ensure_indexes(self) -> None:
        client = self._get_client()
        db = client[self.db_name]
        db["feedback"].create_index([("created_at", ASCENDING)])
        db["feedback"].create_index([("brand", ASCENDING), ("category", ASCENDING)])

    def save_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist feedback document. Raises RuntimeError if MongoDB is unavailable."""
        try:
            client = self._get_client()
            client.admin.command("ping")
            self.ensure_indexes()
            db = client[self.db_name]
            doc = {
                "created_at": datetime.now(UTC).isoformat(),
                "source": payload.get("source", "streamlit_or_api"),
                "brand": payload.get("brand"),
                "category": payload.get("category"),
                "recommended_size": payload.get("recommended_size"),
                "predicted_fit": payload.get("predicted_fit"),
                "actual_fit": payload.get("actual_fit"),
                "comment": payload.get("comment", ""),
                # Privacy minimization: do NOT store raw personal body measurements unless explicitly needed
            }
            res = db["feedback"].insert_one(doc)
            return {"persisted": True, "id": str(res.inserted_id), "storage": "mongodb"}
        except PyMongoError as exc:
            raise RuntimeError("MongoDB unavailable, feedback not persisted") from exc

    def list_recent_feedback(self, limit: int = 20) -> list[dict[str, Any]]:
        try:
            client = self._get_client()
            client.admin.command("ping")
            db = client[self.db_name]
            rows = list(
                db["feedback"]
                .find({}, {"_id": 0, "actual_fit": 1, "predicted_fit": 1, "created_at": 1})
                .sort("created_at", -1)
                .limit(limit)
            )
            return rows
        except PyMongoError as exc:
            raise RuntimeError("MongoDB unavailable") from exc
