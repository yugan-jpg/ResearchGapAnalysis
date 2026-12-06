"""Read-only Atlas Vector Search definition validation."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time

from pymongo.errors import PyMongoError

from app.core.config import BACKEND_DIRECTORY

DEFINITION_PATH = BACKEND_DIRECTORY / "atlas_vector_index.json"


def validate_vector_index(database, index_name, dimensions, definition_path=DEFINITION_PATH):
    checked_at = datetime.now(timezone.utc).isoformat()

    def result(state, message, issues=None, queryable=None):
        return {"status": state, "ready": state == "ready", "message": message,
                "issues": issues or [], "checked_at": checked_at, "index_queryable": queryable}

    try:
        expected = json.loads(Path(definition_path).read_text(encoding="utf-8"))
        fields = expected["fields"]
        if not isinstance(fields, list) or not fields:
            raise ValueError("No index fields")
        for field in fields:
            if (not isinstance(field, dict) or field.get("type") not in ("vector", "filter")
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", field.get("path", ""))):
                raise ValueError("Invalid index field")
            if field["type"] == "vector" and (
                type(field.get("numDimensions")) is not int or field["numDimensions"] < 1
                or field.get("similarity") not in ("cosine", "euclidean", "dotProduct")
            ):
                raise ValueError("Invalid vector configuration")
        if len({field["path"] for field in fields}) != len(fields):
            raise ValueError("Duplicate index field")
    except (OSError, ValueError, TypeError, KeyError):
        return result("unknown", "The local Atlas index definition is unavailable or invalid.")
    try:
        indexes = list(database.paper_chunks.list_search_indexes(name=index_name))
    except (PyMongoError, RuntimeError):
        return result("unknown", "Atlas index metadata could not be read. Check database access and permissions.")
    index = next((entry for entry in indexes if entry.get("name") == index_name), None)
    if index is None:
        return result("missing", "The configured Atlas Vector Search index was not found. Check its name and collection.")
    definition = index.get("latestDefinition")
    if not isinstance(definition, dict) or not isinstance(definition.get("fields"), list):
        return result("unknown", "Atlas did not provide a vector index definition. Check index metadata permissions.")
    actual_fields = definition["fields"]
    issues = []
    for expected_field in fields:
        path = expected_field["path"]
        matches = [field for field in actual_fields if isinstance(field, dict) and field.get("path") == path]
        correct_type = next((field for field in matches if field.get("type") == expected_field["type"]), None)
        if correct_type is None:
            issues.append(f"Field '{path}' requires index type '{expected_field['type']}'.")
            continue
        if expected_field["type"] == "vector":
            for key in ("numDimensions", "similarity"):
                if correct_type.get(key) != expected_field[key]:
                    issues.append(f"Vector field '{path}' requires {key}={expected_field[key]}.")
            if dimensions != expected_field["numDimensions"]:
                issues.append(f"Configured embedding dimensions must match {expected_field['numDimensions']} for '{path}'.")
    queryable = index.get("status") == "READY" and index.get("queryable") is True
    if issues:
        return result("invalid", "Atlas index configuration differs from atlas_vector_index.json. Update the index in Atlas.",
                      issues, queryable)
    if not queryable:
        return result("not_ready", "The Atlas index is not READY and queryable. Wait for index processing.", queryable=False)
    return result("ready", "Atlas index metadata matches the local definition and is queryable.", queryable=True)


class VectorIndexHealthCache:
    """Cache the last index metadata check per process to reduce Atlas reads."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._cached = None

    def get(self, database, index_name, dimensions, ttl_seconds, wait_seconds=None):
        if wait_seconds is None:
            self._lock.acquire()
        elif not self._lock.acquire(timeout=wait_seconds):
            from app.modules.embeddings.errors import VectorSearchError

            raise VectorSearchError("Vector index validation is still in progress.")
        try:
            key = (getattr(database, "client", database), database.name, index_name, dimensions)
            now = self._clock()
            if self._cached is None or self._cached[0] != key or now >= self._cached[1]:
                checked = validate_vector_index(database, index_name, dimensions)
                self._cached = (key, self._clock() + ttl_seconds, checked)
            return dict(self._cached[2])
        finally:
            self._lock.release()


vector_index_health_cache = VectorIndexHealthCache()


def require_vector_index(database, settings, required_paths=None, wait_seconds=None):
    """Fail before a vector query when cached metadata shows configuration drift."""
    from app.modules.embeddings.errors import VectorSearchError

    health = vector_index_health_cache.get(
        database, settings.vector_search_index_name, settings.embedding_dimensions,
        settings.vector_index_health_cache_seconds, wait_seconds=wait_seconds,
    )
    if not health["ready"]:
        issues = health["issues"]
        if required_paths is not None and health["status"] == "invalid" and health["index_queryable"]:
            issues = [issue for issue in issues if any(f"'{path}'" in issue for path in required_paths)]
            if not issues:
                return
        details = " ".join(issues)
        raise VectorSearchError(f"{health['message']} {details}".strip())
