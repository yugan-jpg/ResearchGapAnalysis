from copy import deepcopy
from types import SimpleNamespace

import pytest
from pymongo.errors import OperationFailure

from app.api.routes import health
from app.db.vector_index import DEFINITION_PATH, VectorIndexHealthCache, require_vector_index, validate_vector_index
from app.modules.embeddings.errors import VectorSearchError


@pytest.fixture
def index():
    import json
    definition = json.loads(DEFINITION_PATH.read_text(encoding="utf-8"))
    return {"name": "vectors", "status": "READY", "queryable": True, "latestDefinition": definition}


class IndexCollection:
    def __init__(self, indexes):
        self.indexes = indexes
        self.calls = 0

    def list_search_indexes(self, name):
        self.calls += 1
        if isinstance(self.indexes, Exception):
            raise self.indexes
        return iter(self.indexes)


def database(indexes):
    return SimpleNamespace(client=object(), name="test_db", paper_chunks=IndexCollection(indexes))


def test_index_matches_and_extra_fields_are_allowed(index):
    index["latestDefinition"]["fields"].append({"type": "filter", "path": "extra"})
    assert validate_vector_index(database([index]), "vectors", 384)["status"] == "ready"


@pytest.mark.parametrize("mutation,expected", [
    (lambda fs: fs.pop(), "chunk_id"),
    (lambda fs: fs[-1].update(type="vector"), "chunk_id"),
    (lambda fs: fs[0].update(numDimensions=12), "numDimensions=384"),
    (lambda fs: fs[0].update(similarity="dotProduct"), "similarity=cosine"),
    (lambda fs: fs[0].update(type="filter"), "embedding"),
])
def test_index_drift_is_reported_by_required_field(index, mutation, expected):
    mutation(index["latestDefinition"]["fields"])
    result = validate_vector_index(database([index]), "vectors", 384)
    assert result["status"] == "invalid" and not result["ready"]
    assert expected in " ".join(result["issues"])


def test_runtime_dimensions_and_missing_not_ready_and_unreadable(index):
    assert "384" in str(validate_vector_index(database([index]), "vectors", 123)["issues"])
    assert validate_vector_index(database([]), "vectors", 384)["status"] == "missing"
    index["status"] = "BUILDING"
    assert validate_vector_index(database([index]), "vectors", 384)["status"] == "not_ready"
    index["status"] = "READY"
    index["queryable"] = False
    assert validate_vector_index(database([index]), "vectors", 384)["status"] == "not_ready"
    del index["latestDefinition"]
    assert validate_vector_index(database([index]), "vectors", 384)["status"] == "unknown"
    error = validate_vector_index(database(OperationFailure("secret credential")), "vectors", 384)
    assert error["status"] == "unknown" and "secret credential" not in str(error)


def test_cache_reuses_results_and_rechecks_after_ttl(index):
    clock = [0]
    cache = VectorIndexHealthCache(clock=lambda: clock[0])
    db = database([index])
    assert cache.get(db, "vectors", 384, 60)["ready"]
    db.paper_chunks.indexes = []
    clock[0] = 59
    assert cache.get(db, "vectors", 384, 60)["ready"] and db.paper_chunks.calls == 1
    clock[0] = 60
    assert cache.get(db, "vectors", 384, 60)["status"] == "missing" and db.paper_chunks.calls == 2


def test_health_separates_index_readiness_and_database_status(monkeypatch, index):
    settings = SimpleNamespace(app_name="test", vector_search_index_name="vectors", embedding_dimensions=384,
                               vector_index_health_cache_seconds=60)
    db = database([index])
    monkeypatch.setattr(health, "get_settings", lambda: settings)
    monkeypatch.setattr(health, "get_database", lambda: db)
    monkeypatch.setattr(health, "vector_index_health_cache", VectorIndexHealthCache())
    monkeypatch.setattr(health, "mongo_health", lambda: {"connected": True, "configured": True, "message": "ok"})
    index["latestDefinition"]["fields"].pop()
    response = health.health_check()
    import json
    body = json.loads(response.body)
    assert response.status_code == 200 and body["database"]["connected"]
    assert body["vector_search"]["status"] == "invalid" and "chunk_id" in str(body["vector_search"]["issues"])
    monkeypatch.setattr(health, "mongo_health", lambda: {"connected": False, "configured": True, "message": "down"})
    response = health.health_check()
    assert response.status_code == 503 and json.loads(response.body)["vector_search"]["status"] == "unknown"


def test_invalid_local_definition_is_safe(tmp_path):
    path = tmp_path / "definition.json"
    path.write_text('{"fields":[{"path":"secret token","type":"filter"}]}', encoding="utf-8")
    result = validate_vector_index(database([]), "vectors", 384, path)
    assert result["status"] == "unknown" and "secret token" not in str(result)


def test_plain_semantic_search_does_not_require_comparison_filter(monkeypatch, index):
    import app.db.vector_index as vector_index
    index["latestDefinition"]["fields"].pop()
    db = database([index])
    monkeypatch.setattr(vector_index, "vector_index_health_cache", VectorIndexHealthCache())
    settings = SimpleNamespace(vector_search_index_name="vectors", embedding_dimensions=384,
                               vector_index_health_cache_seconds=60)
    require_vector_index(db, settings, {"embedding"})
    with pytest.raises(VectorSearchError, match="chunk_id"):
        require_vector_index(db, settings)
