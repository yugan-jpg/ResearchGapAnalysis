"""Create a separate layout-corrected paper version. Dry-run unless --apply."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pymongo.errors import PyMongoError
from app.core.config import get_settings
from app.db.mongodb import close_mongo_client, get_database
from app.modules.pdf_processing.chunking import PageAwareChunker
from app.modules.pdf_processing.errors import PdfProcessingError
from app.modules.pdf_processing.extraction import extract_pdf


def reingest(database, paper_id, pdf_path, *, apply=False, chunk_size=1200, overlap=200, preview_pages=()):
    original = database.papers.find_one({"paper_id": paper_id})
    if not original:
        raise ValueError("Original paper was not found.")
    with pdf_path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    original_digest = original.get("content_sha256") or original.get("source_content_sha256")
    if not original_digest or digest != original_digest:
        raise ValueError("The supplied PDF does not match the original paper's stored SHA-256.")
    extraction = extract_pdf(pdf_path)
    chunks = PageAwareChunker(chunk_size, overlap).chunk_pages(extraction.pages)
    metadata = extraction.storage_metadata()
    layout = extraction.layout_extraction_version
    engine = extraction.extraction_engine_version
    version_id = str(uuid5(NAMESPACE_URL, f"{layout}:{engine}:{paper_id}:{digest}:{chunk_size}:{overlap}"))
    result = {"version_paper_id": version_id, "pages": extraction.total_pages, "chunks": len(chunks),
              "applied": apply, **metadata}
    if preview_pages:
        if (len(preview_pages) > 5 or any(page < 1 or page > extraction.total_pages for page in preview_pages)):
            raise ValueError("Select up to five existing PDF pages for preview.")
        by_number = {page.page_number: page for page in extraction.pages}
        result["preview"] = []
        for number in sorted(set(preview_pages)):
            page = by_number.get(number)
            result["preview"].append({"page_number": number, "text": page.text if page else "",
                                      "issues": extraction.page_issues.get(number, ()),
                                      "withheld_regions": [{"start": span.start, "end": span.end,
                                                            "bbox": span.bbox, "kind": span.kind, "issues": span.issues}
                                                           for span in (page.spans if page else ()) if not span.eligible]})
    if not apply:
        return result
    now = datetime.now(timezone.utc)
    paper = {
        "_id": f"{layout}:{version_id}", "paper_id": version_id,
        "version_of_paper_id": paper_id, "source_content_sha256": digest,
        "original_filename": original.get("original_filename", pdf_path.name),
        "file_size": pdf_path.stat().st_size, "total_pages": extraction.total_pages,
        "pages_with_text": extraction.pages_with_text, "total_chunks": len(chunks),
        "status": "processing", "created_at": now, "metadata": extraction.metadata,
        "provenance": "unknown", **metadata,
    }
    database.papers.update_one({"_id": paper["_id"]}, {"$setOnInsert": paper}, upsert=True)
    for chunk in chunks:
        chunk_id = str(uuid5(NAMESPACE_URL, f"{version_id}:{chunk.chunk_index}"))
        source_fields = chunk.storage_fields()
        doc = {
            "_id": f"{layout}:{chunk_id}", "chunk_id": chunk_id, "paper_id": version_id,
            "embedding_status": "pending", "created_at": now, **source_fields,
        }
        database.paper_chunks.update_one({"_id": doc["_id"]}, {"$setOnInsert": doc}, upsert=True)
        saved = database.paper_chunks.find_one({"_id": doc["_id"]})
        if not saved or any(saved.get(key) != value for key, value in source_fields.items()):
            raise ValueError("Existing version chunk differs; no existing data was overwritten.")
    database.papers.update_one({"_id": paper["_id"], "status": "processing"}, {"$set": {"status": "processed"}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--preview-page", action="append", type=int, default=[], help="PDF page number. Repeat up to five times.")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    try:
        result = reingest(get_database(), args.paper_id, args.pdf, apply=args.apply, chunk_size=settings.pdf_chunk_size,
                          overlap=settings.pdf_chunk_overlap, preview_pages=args.preview_page)
        print(json.dumps(result, indent=2))
    except (PyMongoError, OSError, ValueError, RuntimeError, PdfProcessingError) as error:
        if isinstance(error, PyMongoError):
            raise SystemExit("Database operation failed; the original records were not changed.")
        raise SystemExit(str(error))
    finally:
        close_mongo_client()


if __name__ == "__main__":
    main()
