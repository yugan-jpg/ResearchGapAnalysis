"""Retrieve a bounded set of exact, trusted claims from the existing Atlas index."""

from collections import defaultdict
from datetime import datetime, timezone
from itertools import zip_longest
import time

from pymongo import timeout
from pymongo.errors import PyMongoError

from app.db.vector_index import require_vector_index
from app.modules.claim_extraction.quality import normalize_claim
from app.modules.claim_extraction.selection import trusted_claims
from app.modules.contradiction_detection.repository import _digest
from app.modules.embeddings.errors import EmbeddingError
from app.modules.embeddings.repository import EmbeddingRepository
from app.modules.embeddings.service import get_embedding_service
from app.schemas.devils_advocate import EvidenceItem, RetrievalConfig, RetrievalCoverage

RETRIEVAL_VERSION = "critic-retrieval-v1"
QUERY_CHARS = 450
CONTEXT_RADIUS = 240


def retrieval_config(settings):
    return RetrievalConfig(
        version=RETRIEVAL_VERSION, embedding_model=settings.embedding_model_name,
        embedding_dimensions=settings.embedding_dimensions, vector_index=settings.vector_search_index_name,
        candidate_multiplier=settings.vector_search_candidate_multiplier, max_queries=settings.critic_retrieval_queries,
        top_k=settings.critic_retrieval_top_k, max_claims=settings.critic_retrieval_max_claims,
        claims_per_paper=settings.critic_retrieval_claims_per_paper,
        timeout_seconds=settings.critic_retrieval_timeout_seconds, context_bytes=settings.critic_max_context_bytes,
    )


def claim_evidence(database, row, *, reference, origin, comparison_id=None):
    """Capture attribution context and bind the exact verified claim to its current source."""
    quote = row.get("supporting_evidence", row.get("quote"))
    source = {key: row[key] for key in ("paper_id", "chunk_id", "page_number")}
    chunk = database.paper_chunks.find_one(source, {"text": 1})
    text = chunk.get("text") if chunk else None
    if not isinstance(text, str) or quote not in text:
        return None
    paper = database.papers.find_one({"paper_id": source["paper_id"]}, {"metadata.title": 1}) or {}
    title = (paper.get("metadata") or {}).get("title")
    title = title.strip()[:300] if isinstance(title, str) else None
    start = text.index(quote)
    before = text[max(0, start - CONTEXT_RADIUS):start].strip()
    end = start + len(quote)
    after = text[end:end + CONTEXT_RADIUS].strip()
    surrounding = f"{before} [quoted span] {after}" if before or after else None
    return EvidenceItem(reference=reference, origin=origin, kind="trusted_claim", **source, quote=quote,
                        claim_id=row["claim_id"], claim_text=row["claim_text"], category=row["category"],
                        comparison_id=comparison_id, paper_title=title, surrounding_text=surrounding,
                        source_fingerprint=_digest([row["claim_id"], row["claim_text"], row["category"], quote, text, title]))


def evidence_current(database, evidence, mode):
    by_paper = defaultdict(list)
    for item in evidence:
        if item.kind == "trusted_claim":
            by_paper[item.paper_id].append(item)
    for paper_id, items in by_paper.items():
        claim_ids = list({item.claim_id for item in items})
        rows, _, _ = trusted_claims(database, paper_id=paper_id, claim_ids=claim_ids,
                                    limit=len(claim_ids), provenance_mode=mode)
        claims = {row["claim_id"]: row for row in rows}
        for item in items:
            row = claims.get(item.claim_id)
            if row is None or item != claim_evidence(database, row, reference=item.reference, origin=item.origin,
                                                     comparison_id=item.comparison_id):
                return False
    return True


def focused_queries(gap, premises, maximum):
    priority = []
    if gap.limitation_analysis:
        analysis = gap.limitation_analysis
        priority = [*analysis.unsupported_assumptions[:1], analysis.affected_inference]
    texts = (gap.research_question, gap.description, *priority, *premises.values(), gap.unresolved_question)
    distinct = {}
    for text in texts:
        query = " ".join(text.split())[:QUERY_CHARS]
        if query:
            distinct.setdefault(normalize_claim(query), query)
    return list(distinct.values())[:maximum]


def _coverage(status, searched_at, planned, reports, limitations, *, eligible=0, raw=0, excluded=0):
    return RetrievalCoverage(status=status, searched_at=searched_at, queries_planned=planned,
                             queries_completed=len(reports), queries_at_limit=sum(at_limit for _, at_limit in reports),
                             eligible_chunks=eligible, contextual_only_chunks=raw, excluded_chunks=excluded,
                             included_claims=0, limitations=sorted(limitations))


def retrieve(database, settings, config, mode, queries, original, embedder=None):
    """Search the question and premises, interleave ranks, and admit claims through trusted_claims."""
    started = datetime.now(timezone.utc)
    deadline = time.monotonic() + config.timeout_seconds
    reports, limitations = [], set()
    try:
        with timeout(config.timeout_seconds):
            require_vector_index(database, settings, {"embedding", "embedding_status", "embedding_model", "embedding_dimensions"})
        vectors = (embedder or get_embedding_service()).embed_texts(queries)
    except (EmbeddingError, PyMongoError, RuntimeError):
        return [], _coverage("failed", started, len(queries), reports, {"retrieval_unavailable"})

    filters = {"embedding_status": "ready", "embedding_model": config.embedding_model,
               "embedding_dimensions": config.embedding_dimensions}
    repository = EmbeddingRepository(database)
    for vector in vectors:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            limitations.add("retrieval_deadline")
            break
        try:
            with timeout(remaining):
                hits = repository.vector_search(vector, config.vector_index, config.top_k,
                                                config.top_k * config.candidate_multiplier, embedding_filter=filters)
        except (EmbeddingError, PyMongoError, RuntimeError):
            limitations.add("query_failed")
            continue
        # Separate rank from evidence eligibility and never pass the indexed text to the critic.
        identities = [(hit["paper_id"], hit["chunk_id"]) for hit in hits[:config.top_k]
                      if isinstance(hit.get("paper_id"), str) and isinstance(hit.get("chunk_id"), str)]
        reports.append((identities, len(hits) >= config.top_k))

    if not reports:
        return [], _coverage("failed", started, len(queries), reports, limitations | {"retrieval_unavailable"})
    if len(reports) != len(queries) and not limitations:
        limitations.add("query_failed")
    ranked = list(dict.fromkeys(hit for round_hits in zip_longest(*(hits for hits, _ in reports))
                                for hit in round_hits if hit is not None))
    if not ranked:
        status = "incomplete" if limitations else "empty"
        return [], _coverage(status, started, len(queries), reports, limitations)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return [], _coverage("incomplete", started, len(queries), reports, limitations | {"retrieval_deadline"})
    try:
        with timeout(remaining):
            claims, eligible, raw, excluded = _trusted_hits(database, mode, ranked, reports, original, config, limitations)
    except PyMongoError:
        return [], _coverage("incomplete", started, len(queries), reports, limitations | {"query_failed"})
    incomplete = limitations - {"unverified_retrieved_passages"}
    status = "incomplete" if incomplete or (raw and not claims) else "complete" if claims else "empty"
    return claims, _coverage(status, started, len(queries), reports, limitations, eligible=eligible,
                             raw=raw, excluded=excluded)


def _trusted_hits(database, mode, ranked, reports, original, config, limitations):
    paper_ids = list({paper_id for paper_id, _ in ranked})
    papers = {paper["paper_id"] for paper in database.papers.find(
        {"paper_id": {"$in": paper_ids}, "provenance": mode}, {"paper_id": 1})}
    if any(at_limit and any(paper_id not in papers for paper_id, _ in hits) for hits, at_limit in reports):
        limitations.add("provenance_postfilter_at_limit")

    by_paper, by_chunk = defaultdict(list), defaultdict(list)
    for paper_id, chunk_id in ranked:
        if paper_id in papers:
            by_paper[paper_id].append(chunk_id)
    for paper_id, chunk_ids in by_paper.items():
        rows, next_cursor, _ = trusted_claims(database, paper_id=paper_id, chunk_ids=chunk_ids,
                                              limit=config.claims_per_paper, provenance_mode=mode)
        if next_cursor:
            limitations.add("trusted_claim_page_limit")
        for row in rows:
            by_chunk[(paper_id, row["chunk_id"])].append(row)

    seen_ids = {item.claim_id for item in original}
    seen_quotes = {normalize_claim(item.quote) for item in original if item.kind == "trusted_claim"}
    claims = []
    # Take one claim per ranked chunk before considering additional claims from those chunks.
    for group in zip_longest(*(by_chunk[hit] for hit in ranked if hit in by_chunk)):
        for row in group:
            if row is None:
                continue
            quote_key = normalize_claim(row["supporting_evidence"])
            if row["claim_id"] in seen_ids or quote_key in seen_quotes:
                continue
            if len(claims) >= config.max_claims:
                limitations.add("claim_limit")
                break
            item = claim_evidence(database, row, reference=f"R{len(claims) + 1}", origin="retrieved")
            if item is None:
                limitations.add("retrieved_source_changed")
                continue
            claims.append(item)
            seen_ids.add(item.claim_id)
            seen_quotes.add(quote_key)
        if "claim_limit" in limitations:
            break
    eligible = sum(map(len, by_paper.values()))
    raw = eligible - len(by_chunk)
    if raw:
        limitations.add("unverified_retrieved_passages")
    return claims, eligible, raw, len(ranked) - eligible
