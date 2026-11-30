"""Check the configured Atlas vector index without modifying it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo.errors import PyMongoError

from app.core.config import get_settings
from app.db.mongodb import close_mongo_client, get_database
from app.db.vector_index import validate_vector_index


def main():
    settings = get_settings()
    try:
        result = validate_vector_index(get_database(), settings.vector_search_index_name, settings.embedding_dimensions)
    except (PyMongoError, RuntimeError):
        print("Vector index status: unknown. Check MongoDB connection settings and permissions.")
        return 2
    finally:
        close_mongo_client()
    print(f"Vector index status: {result['status']}")
    print(result["message"])
    for issue in result["issues"]:
        print(f"- {issue}")
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
