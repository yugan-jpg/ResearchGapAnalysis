from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.db.mongodb import get_database, mongo_health
from app.db.vector_index import vector_index_health_cache
from pymongo.errors import PyMongoError

router = APIRouter(tags=["system"])


@router.get("/health", summary="Check API and MongoDB availability")
def health_check() -> JSONResponse:
    """Lightweight health endpoint; it never returns connection credentials."""
    settings = get_settings()
    database = mongo_health()
    vector_search = {"status": "unknown", "ready": False,
                     "message": "Vector index validation is unavailable while MongoDB is disconnected.",
                     "issues": [], "checked_at": None, "index_queryable": None}
    if database["connected"]:
        try:
            vector_search = vector_index_health_cache.get(
                get_database(), settings.vector_search_index_name, settings.embedding_dimensions,
                settings.vector_index_health_cache_seconds,
            )
        except (PyMongoError, RuntimeError):
            vector_search["message"] = "Atlas index metadata could not be read. Check database access and permissions."
    payload = {
        "status": "ok" if database["connected"] else "degraded",
        "service": settings.app_name,
        "database": database,
        "vector_search": vector_search,
    }
    response_status = status.HTTP_200_OK if database["connected"] else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=response_status, content=payload)
