from pydantic import BaseModel


class MongoHealth(BaseModel):
    configured: bool
    connected: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    service: str
    database: MongoHealth
    vector_search: "VectorIndexHealth"


class VectorIndexHealth(BaseModel):
    status: str
    ready: bool
    message: str
    issues: list[str]
    checked_at: str | None
    index_queryable: bool | None = None
