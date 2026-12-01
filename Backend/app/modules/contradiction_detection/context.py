"""Build a bounded, source-addressable context snapshot for both assessors."""

import json
from hashlib import sha256

from app.modules.claim_extraction.errors import LLMConfigurationError
from app.schemas.comparisons import Candidate, ClaimSource, ComparisonContext, ContextPassage, ContextSide

PROMPT_VERSION = "comparison-prompt-v3"
CONTEXT_VERSION = "comparison-context-v1"


class ContextBudgetError(LLMConfigurationError):
    """A required exact quotation cannot fit within the context budget."""


def context_hash(context: ComparisonContext) -> str:
    value = json.dumps(context.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(value.encode("utf-8")).hexdigest()


def _bytes(value) -> int:
    return len(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))


def build_claim_context(database, claim: ClaimSource, side_limit: int) -> ContextSide:
    paper = database.papers.find_one({"paper_id": claim.paper_id}, {"metadata": 1}) or {}
    chunk = database.paper_chunks.find_one(
        {"paper_id": claim.paper_id, "chunk_id": claim.chunk_id, "page_number": claim.page_number},
        {"text": 1, "chunk_index": 1},
    )
    if not chunk or claim.supporting_evidence not in chunk.get("text", ""):
        raise LLMConfigurationError("A comparison source passage is unavailable or changed.")
    source = chunk["text"]
    position = source.index(claim.supporting_evidence)
    start, end = position, position + len(claim.supporting_evidence)
    passage = ContextPassage(paper_id=claim.paper_id, chunk_id=claim.chunk_id,
                             page_number=claim.page_number, text=claim.supporting_evidence)
    item = ContextSide(claim=claim, metadata={}, passages=[passage])
    if _bytes(item.model_dump(mode="json")) > side_limit:
        raise ContextBudgetError("Comparison evidence exceeds the configured context budget.")

    metadata = paper.get("metadata")
    if isinstance(metadata, dict):
        for field in ("title", "author", "doi"):
            value = metadata.get(field)
            if isinstance(value, str) and value.strip():
                item.metadata[field] = value.strip()[:500]
                if _bytes(item.model_dump(mode="json")) > side_limit:
                    del item.metadata[field]

    # Extend symmetrically around the exact quotation, never truncating it.
    low, high = 0, max(start, len(source) - end)
    while low < high:
        amount = (low + high + 1) // 2
        passage.text = source[max(0, start - amount):min(len(source), end + amount)]
        if _bytes(item.model_dump(mode="json")) <= side_limit:
            low = amount
        else:
            high = amount - 1
    passage.text = source[max(0, start - low):min(len(source), end + low)]

    index = chunk.get("chunk_index")
    if type(index) is int:
        for neighbor in database.paper_chunks.find(
            {"paper_id": claim.paper_id, "chunk_index": {"$in": [index - 1, index + 1]}},
            {"chunk_id": 1, "page_number": 1, "text": 1, "chunk_index": 1},
        ).sort("chunk_index", 1):
            if (not isinstance(neighbor.get("text"), str) or not isinstance(neighbor.get("chunk_id"), str)
                    or type(neighbor.get("page_number")) is not int or neighbor["page_number"] < 1):
                continue
            extra = ContextPassage(paper_id=claim.paper_id, chunk_id=neighbor["chunk_id"],
                                   page_number=neighbor["page_number"], text="")
            item.passages.append(extra)
            text = neighbor["text"]
            low, high = 0, len(text)
            while low < high:
                amount = (low + high + 1) // 2
                extra.text = text[:amount]
                if _bytes(item.model_dump(mode="json")) <= side_limit:
                    low = amount
                else:
                    high = amount - 1
            extra.text = text[:low]
            if not extra.text.strip():
                item.passages.pop()
    return item


def build_context(database, candidate: Candidate, settings) -> ComparisonContext:
    # The budget measures the JSON-serialized scientific payload, including
    # exact evidence, identifiers and JSON escapes. The fixed system prompt,
    # transport wrapper and model output have separate provider limits.
    side_limit = min(settings.comparison_context_side_bytes, (settings.comparison_context_total_bytes - 32) // 2)
    sides = {side: build_claim_context(database, getattr(candidate, side), side_limit) for side in ("left", "right")}
    context = ComparisonContext(**sides)
    if _bytes(context.model_dump(mode="json")) > settings.comparison_context_total_bytes:
        raise LLMConfigurationError("Comparison context exceeds the configured total budget.")
    return context
