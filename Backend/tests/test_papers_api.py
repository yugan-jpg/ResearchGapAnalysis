import asyncio
from pathlib import Path

import mongomock
import pytest
from fastapi import HTTPException
from pymongo.errors import PyMongoError
from starlette.datastructures import Headers, UploadFile

from app.api.routes import papers as papers_route
from app.modules.pdf_processing.chunking import TextChunk
from app.modules.pdf_processing.extraction import ExtractedPage, ExtractionResult
from app.modules.pdf_processing.repository import PaperRepository
from app.modules.pdf_processing.upload import SavedUpload
from app.modules.pdf_processing.upload import stream_upload_to_temporary_file


def _upload_file(bytes_io, name: str, content: bytes, content_type: str = "application/pdf") -> UploadFile:
    return UploadFile(file=bytes_io(content), filename=name, headers=Headers({"content-type": content_type}))


def test_upload_duplicate_and_metadata_lookup(monkeypatch, pdf_factory, bytes_io) -> None:
    database = mongomock.MongoClient().phase2_api_test
    monkeypatch.setattr(papers_route, "get_database", lambda: database)
    content = pdf_factory(["Research abstract and methods."])

    result = asyncio.run(papers_route.upload_paper(_upload_file(bytes_io, "study.pdf", content)))
    assert result.status == "processed"
    assert result.provenance == "unknown"
    assert result.layout_extraction_version == "layout-v2"
    assert result.extraction_engine == "pymupdf_text_dict"
    assert result.extraction_quality.usable_pages == 1
    assert database.papers.find_one({"paper_id": result.paper_id})["provenance"] == "unknown"
    chunk = database.paper_chunks.find_one({"paper_id": result.paper_id})
    assert chunk["text"] == "Research abstract and methods."
    assert chunk["page_text_start"] == 0 and chunk["source_spans"][0]["end"] == len(chunk["text"])

    metadata = papers_route.get_paper(result.paper_id)
    assert metadata.original_filename == "study.pdf"
    assert metadata.filename == "study.pdf"
    assert metadata.extraction_quality == result.extraction_quality

    with pytest.raises(HTTPException) as error:
        asyncio.run(papers_route.upload_paper(_upload_file(bytes_io, "study.pdf", content)))
    assert error.value.status_code == 409


def test_rejects_invalid_signature(bytes_io) -> None:
    with pytest.raises(HTTPException) as error:
        asyncio.run(papers_route.upload_paper(_upload_file(bytes_io, "study.pdf", b"not a PDF")))
    assert error.value.status_code == 400


def test_lists_papers_with_frontend_filename(monkeypatch) -> None:
    database = mongomock.MongoClient().phase2_list_test
    repository = PaperRepository(database)
    stored = repository.create_paper(
        SavedUpload(Path("paper.pdf"), "paper.pdf", 55, "b" * 64),
        ExtractionResult(1, [ExtractedPage(1, "Text")], {}),
        [TextChunk(0, 1, "Text")],
    )
    monkeypatch.setattr(papers_route, "get_database", lambda: database)

    result = papers_route.list_papers(skip=0, limit=20)

    assert result.total == 1
    assert result.papers[0].paper_id == stored["paper_id"]
    assert result.papers[0].filename == "paper.pdf"
    assert result.papers[0].layout_extraction_version is None
    assert result.papers[0].extraction_quality is None


def test_rejects_oversized_stream(bytes_io) -> None:
    file = _upload_file(bytes_io, "study.pdf", b"%PDF-" + (b"x" * 1024))
    with pytest.raises(Exception) as error:
        asyncio.run(stream_upload_to_temporary_file(file, "study.pdf", max_bytes=100))
    assert "20 MB" in str(error.value)


def test_partial_text_and_sparse_pages_are_reported(monkeypatch, pdf_factory, bytes_io):
    database = mongomock.MongoClient().partial_pdf_test
    monkeypatch.setattr(papers_route, "get_database", lambda: database)
    result = asyncio.run(papers_route.upload_paper(_upload_file(bytes_io, "partial.pdf", pdf_factory(["Short text.", ""]))))
    assert result.pages_with_text == 1 and result.total_pages == 2
    assert len(result.extraction_warnings) == 2 and "OCR" in result.extraction_warnings[0]
    assert papers_route.get_paper(result.paper_id).extraction_warnings == result.extraction_warnings
    assert papers_route.list_papers(skip=0, limit=20).papers[0].extraction_warnings == result.extraction_warnings


@pytest.mark.parametrize("error_type,expected_status", [(PyMongoError, 503), (RuntimeError, 503), (ValueError, 500)])
def test_upload_never_exposes_internal_errors(monkeypatch, pdf_factory, bytes_io, caplog, error_type, expected_status):
    secret = "mongodb://private-user:secret-password@example.invalid/api-key"
    def fail():
        raise error_type(secret)
    monkeypatch.setattr(papers_route, "get_database", fail)
    with pytest.raises(HTTPException) as error:
        asyncio.run(papers_route.upload_paper(_upload_file(bytes_io, "study.pdf", pdf_factory(["Some text."]))))
    assert error.value.status_code == expected_status
    assert secret not in str(error.value.detail) and secret not in caplog.text
