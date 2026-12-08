from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re
from typing import Any

from pymongo import ASCENDING
from pymongo.database import Database
from pymongo.errors import OperationFailure, PyMongoError

from app.modules.embeddings.errors import EmbeddingStorageError, VectorSearchError
from app.modules.pdf_processing.text import RetrievalEdit

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class EmbeddingCandidate:
    chunk_id: str
    paper_id: str
    text: str
    retrieval_edits: list[RetrievalEdit] | None = None


class EmbeddingRepository:
    """MongoDB operations for embedding backfills and Atlas Vector Search."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def count_candidates(self, model_name: str, dimensions: int, paper_id: str | None, force: bool) -> int:
        return self.database.paper_chunks.count_documents(self._candidate_filter(model_name, dimensions, paper_id, force))

    def get_candidates(
        self,
        model_name: str,
        dimensions: int,
        paper_id: str | None,
        force: bool,
        limit: int,
    ) -> list[EmbeddingCandidate]:
        try:
            documents = self.database.paper_chunks.find(
                self._candidate_filter(model_name, dimensions, paper_id, force),
                {"_id": 0, "chunk_id": 1, "paper_id": 1, "text": 1, "retrieval_edits": 1},
            ).sort([("paper_id", ASCENDING), ("chunk_index", ASCENDING)]).limit(limit)
            return [EmbeddingCandidate(**document) for document in documents]
        except (PyMongoError, TypeError) as error:
            raise EmbeddingStorageError("The database could not read chunks for embedding.") from error

    def store_embeddings(
        self,
        candidates: list[EmbeddingCandidate],
        vectors: list[list[float]],
        model_name: str,
        dimensions: int,
    ) -> int:
        if len(candidates) != len(vectors):
            raise EmbeddingStorageError("The number of chunks and embeddings does not match.")
        now = datetime.now(timezone.utc)
        if not candidates:
            return 0
        try:
            modified_count = 0
            for candidate, vector in zip(candidates, vectors, strict=True):
                result = self.database.paper_chunks.update_one(
                    {"chunk_id": candidate.chunk_id},
                    {
                        "$set": {
                            "embedding": vector,
                            "embedding_model": model_name,
                            "embedding_dimensions": dimensions,
                            "embedding_status": "ready",
                            "embedded_at": now,
                        }
                    },
                )
                modified_count += result.modified_count
            return modified_count
        except PyMongoError as error:
            raise EmbeddingStorageError("The database could not store generated embeddings.") from error

    def vector_search(
        self,
        query_vector: list[float],
        index_name: str,
        top_k: int,
        num_candidates: int,
        *,
        paper_id: str | None = None,
        embedding_filter: dict[str, Any] | None = None,
        chunk_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": index_name,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": num_candidates,
                    "limit": top_k,
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "chunk_id": 1,
                    "paper_id": 1,
                    "chunk_index": 1,
                    "page_number": 1,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        filters = dict(embedding_filter or {})
        if paper_id is not None:
            filters["paper_id"] = paper_id
        if filters:
            clauses = [{field: {"$eq": value}} for field, value in filters.items()]
            if chunk_ids is not None:
                clauses.append({"chunk_id": {"$in": chunk_ids}})
            pipeline[0]["$vectorSearch"]["filter"] = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        try:
            return list(self.database.paper_chunks.aggregate(pipeline))
        except (OperationFailure, PyMongoError, TypeError) as error:
            # Atlas driver messages can contain connection details or source data.
            # Log only a known missing-filter field and numeric driver metadata.
            match = re.search(r"Path ['\"]([A-Za-z_][A-Za-z_0-9]*)['\"] needs to be indexed as filter", str(error))
            allowed = {"paper_id", "chunk_id", "embedding_model", "embedding_dimensions", "embedding_status"}
            missing = match.group(1) if match and match.group(1) in allowed else "unknown"
            code = getattr(error, "code", None)
            logger.warning("Atlas vector search failed type=%s code=%s missing_filter=%s timeout=%s",
                           type(error).__name__, code if type(code) is int else "unavailable",
                           missing, bool(getattr(error, "timeout", False)))
            if missing != "unknown":
                raise VectorSearchError(
                    f"Atlas Vector Search is missing the '{missing}' filter field. "
                    "Update the index using atlas_vector_index.json and wait until it is ready."
                ) from error
            raise VectorSearchError(
                "Vector search is unavailable. Confirm that the Atlas Vector Search index is created, active, and named correctly."
            ) from error

    @staticmethod
    def _candidate_filter(model_name: str, dimensions: int, paper_id: str | None, force: bool) -> dict[str, Any]:
        query: dict[str, Any] = {"text": {"$type": "string", "$ne": ""}}
        if paper_id:
            query["paper_id"] = paper_id
        if not force:
            query["$or"] = [
                {"embedding": {"$exists": False}},
                {"embedding_model": {"$ne": model_name}},
                {"embedding_dimensions": {"$ne": dimensions}},
                {"embedding_status": {"$ne": "ready"}},
            ]
        return query
