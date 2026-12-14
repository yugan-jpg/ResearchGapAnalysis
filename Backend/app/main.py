from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.health import router as health_router
from app.api.routes.claims import router as claims_router
from app.api.routes.comparisons import router as comparisons_router
from app.api.routes.embeddings import router as embeddings_router
from app.api.routes.papers import router as papers_router
from app.api.routes.search import router as search_router
from app.api.routes.research_gaps import router as research_gaps_router
from app.api.routes.devils_advocate import router as devils_advocate_router
from app.api.routes.analysis import router as analysis_router
from app.api.routes.auth import router as auth_router
from app.core.config import get_settings
from app.db.indexes import initialize_database
from app.db.mongodb import close_mongo_client, get_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if settings.auto_initialize_database:
        initialize_database(get_database())
    yield
    close_mongo_client()


settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

# The React frontend reads VITE_API_BASE_URL and makes HTTP requests. Restrict
# browser access to its configured origin rather than allowing all origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(health_router, prefix=settings.api_prefix)
app.include_router(papers_router, prefix=settings.api_prefix)
app.include_router(embeddings_router, prefix=settings.api_prefix)
app.include_router(search_router, prefix=settings.api_prefix)
app.include_router(claims_router, prefix=settings.api_prefix)
app.include_router(comparisons_router, prefix=settings.api_prefix)
app.include_router(research_gaps_router, prefix=settings.api_prefix)
app.include_router(devils_advocate_router, prefix=settings.api_prefix)
app.include_router(analysis_router, prefix=settings.api_prefix)
app.include_router(auth_router, prefix=settings.api_prefix)


@app.get("/", tags=["system"], include_in_schema=False)
def root() -> dict[str, str]:
    return {"message": "Scientific Literature Gap Discovery API. See /docs for endpoints."}
