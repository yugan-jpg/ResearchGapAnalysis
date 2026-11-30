"""Opt-in read-only Atlas index check."""
import os

import pytest


@pytest.mark.skipif(os.getenv("RUN_ATLAS_VECTOR_INDEX_TEST") != "1", reason="Live Atlas index test is opt-in.")
def test_live_atlas_index_matches_local_definition():
    from app.core.config import get_settings
    from app.db.mongodb import close_mongo_client, get_database
    from app.db.vector_index import validate_vector_index

    settings = get_settings()
    try:
        result = validate_vector_index(get_database(), settings.vector_search_index_name, settings.embedding_dimensions)
        assert result["ready"], f"{result['message']} {'; '.join(result['issues'])}"
    finally:
        close_mongo_client()
