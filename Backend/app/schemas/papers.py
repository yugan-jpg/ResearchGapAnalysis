from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ExtractionIssue(BaseModel):
    category: Literal["observed", "heuristic"]
    page_count: int = Field(ge=1)
    sample_pages: list[int]


class ExtractionQuality(BaseModel):
    status: Literal["acceptable", "questionable"]
    usable_pages: int = Field(ge=1)
    issues: dict[str, ExtractionIssue]


class PaperExtractionMetadata(BaseModel):
    paper_id: str
    total_pages: int
    pages_with_text: int
    total_chunks: int
    status: str
    extraction_warnings: list[str] = Field(default_factory=list)
    provenance: str = "unknown"
    layout_extraction_version: str | None = None
    extraction_engine: str | None = None
    extraction_engine_version: str | None = None
    extraction_quality: ExtractionQuality | None = None


class PaperUploadResponse(PaperExtractionMetadata):
    message: str = "PDF processed successfully"
    filename: str


class PaperMetadataResponse(PaperExtractionMetadata):
    filename: str
    original_filename: str
    file_size: int
    content_sha256: str | None = None
    source_content_sha256: str | None = None
    version_of_paper_id: str | None = None
    created_at: datetime
    metadata: dict[str, str] = Field(default_factory=dict)


class PaperListResponse(BaseModel):
    papers: list[PaperMetadataResponse]
    total: int
    skip: int
    limit: int
