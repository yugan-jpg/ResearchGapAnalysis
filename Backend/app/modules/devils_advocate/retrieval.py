"""Retrieve a bounded set of exact, trusted claims from the existing Atlas index."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import zip_longest
import time

from pymongo import timeout
from pymongo.errors import PyMongoError

from app.db.vector_index import require_vector_index
from app.modules.claim_extraction.quality import normalize_claim
from app.modules.claim_extraction.selection import trusted_claims
from app.modules.contradiction_detection.repository import _digest
from app.modules.embeddings.errors import EmbeddingDeadline, EmbeddingError
from app.modules.embeddings.repository import EmbeddingRepository
from app.modules.embeddings.service import cosine_similarity, get_embedding_service
from app.schemas.devils_advocate import EvidenceItem, RetrievalConfig, RetrievalCoverage

RETRIEVAL_VERSION = "critic-retrieval-v3"
QUERY_CHARS = 450
CONTEXT_RADIUS = 240


def retrieval_config(settings):
    return RetrievalConfig(
        version=RETRIEVAL_VERSION, embedding_model=settings.embedding_model_name,
        embedding_dimensions=settings.embedding_dimensions, vector_index=settings.vector_search_index_name,
        candidate_multiplier=settings.vector_search_candidate_multiplier, max_queries=settings.critic_retrieval_queries,
        top_k=settings.critic_retrieval_top_k, max_claims=settings.critic_retrieval_max_claims,
        claims_per_paper=settings.critic_retrieval_claims_per_paper,
        timeout_seconds=settings.critic_retrieval_timeout_seconds,
        embedding_readiness_timeout_seconds=settings.embedding_readiness_timeout_seconds,
        context_bytes=settings.critic_max_context_bytes,
    )


def claim_window(text, quote):
    start = text.index(quote)
    end = start + len(quote)
    left, right = max(0, start - CONTEXT_RADIUS), min(len(text), end + CONTEXT_RADIUS)
    before, after = text[left:start].strip(), text[end:right].strip()
    return left, right, f"{before} [quoted span] {after}" if before or after else None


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
    _, _, surrounding = claim_window(text, quote)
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
    analysis = gap.limitation_analysis
    assumptions = set(analysis.unsupported_assumptions) if analysis else set()
    focus = analysis.affected_inference if analysis else gap.unresolved_question
    texts = (gap.research_question, focus, gap.description, *premises.values())
    distinct = {}
    for text in texts:
        if text in assumptions:
            continue
        query = " ".join(text.split())[:QUERY_CHARS]
        terms = frozenset(normalize_claim(query).split())
        if terms:
            distinct.setdefault(terms, query)
    return list(distinct.values())[:maximum]


@contextmanager
def stage_time(coverage, stage, clock=time.monotonic):
    started = clock()
    try:
        yield
    finally:
        coverage.stage_ms[stage] = coverage.stage_ms.get(stage, 0) + max(0, round((clock() - started) * 1000))


def _remaining(deadline, clock):
    remaining = deadline - clock()
    if remaining <= 0:
        raise EmbeddingDeadline("The ready retrieval deadline elapsed.")
    return remaining


def _encode(embedder, texts, deadline, clock):
    _remaining(deadline, clock)
    timed = getattr(embedder, "embed_texts_until", None)
    vectors = timed(texts, deadline, clock=clock) if timed else embedder.embed_texts(texts)
    _remaining(deadline, clock)
    return vectors


def retrieve(database, settings, config, mode, queries, original, embedder=None, *, clock=time.monotonic):
    """Search claims using a separate readiness wait and a single ready-search deadline."""
    coverage = RetrievalCoverage(status="failed", execution="not_started", searched_at=datetime.now(timezone.utc),
                                 queries_planned=len(queries), queries_attempted=0, queries_completed=0, queries_at_limit=0,
                                 eligible_chunks=0, contextual_only_chunks=0, excluded_chunks=0, included_claims=0,
                                 claims_considered=0, claims_selected=0, limitations=[])
    embedder = embedder if embedder is not None else get_embedding_service()
    coverage.embedding_before = getattr(embedder, "readiness", "unknown")
    try:
        with stage_time(coverage, "initialization", clock):
            if ensure_ready := getattr(embedder, "ensure_ready", None):
                ensure_ready(config.embedding_readiness_timeout_seconds or settings.embedding_readiness_timeout_seconds)
    except (EmbeddingError, RuntimeError):
        coverage.failed_stage = "initialization"
        coverage.limitations = ["embedding_initialization_unavailable"]
        return [], coverage
    finally:
        coverage.embedding_after = getattr(embedder, "readiness", "unknown")

    deadline = clock() + config.timeout_seconds
    coverage.execution = "failed"
    try:
        remaining = _remaining(deadline, clock)
        with stage_time(coverage, "index_validation", clock), timeout(remaining):
            require_vector_index(database, settings, {"embedding", "embedding_status", "embedding_model", "embedding_dimensions"},
                                 remaining)
    except (EmbeddingError, PyMongoError, RuntimeError):
        coverage.failed_stage = "index_validation"
        reason = "retrieval_deadline" if clock() >= deadline else "index_validation_failed"
        coverage.limitations = [reason, "retrieval_unavailable"]
        return [], coverage
    try:
        with stage_time(coverage, "encoding", clock):
            vectors = _encode(embedder, queries, deadline, clock)
    except (EmbeddingError, RuntimeError) as error:
        coverage.failed_stage = "encoding"
        reason = "retrieval_deadline" if isinstance(error, EmbeddingDeadline) else "embedding_encoding_failed"
        coverage.limitations = [reason, "retrieval_unavailable"]
        return [], coverage

    reports, limitations = _search(database, config, vectors, deadline, coverage, clock)
    if not reports:
        coverage.failed_stage = "atlas_search"
        coverage.limitations = sorted(limitations | {"retrieval_unavailable"})
        return [], coverage
    coverage.execution = "completed" if len(reports) == len(queries) else "partial"
    if coverage.execution == "partial":
        coverage.failed_stage = "atlas_search"
        if not limitations:
            limitations.add("query_failed")
    ranked = list(dict.fromkeys(hit for round_hits in zip_longest(*(hits for hits, _ in reports))
                                for hit in round_hits if hit is not None))

    claims = []
    stage = "trusted_claim_selection"
    try:
        if ranked:
            with stage_time(coverage, stage, clock), timeout(_remaining(deadline, clock)):
                pool = _trusted_hits(database, mode, ranked, reports, original, config, coverage, limitations)
            if pool:
                stage = "claim_ranking"
                with stage_time(coverage, stage, clock):
                    claim_vectors = _encode(embedder, [row["claim_text"] for row in pool], deadline, clock)
                    winning_claims = _rank_claims(pool, claim_vectors, vectors, config.max_claims)
                if len(pool) > config.max_claims:
                    limitations.add("claim_limit")
                    coverage.omissions["retrieved_claim_limit"] = len(pool) - config.max_claims
                stage = "trusted_claim_selection"
                with stage_time(coverage, stage, clock), timeout(_remaining(deadline, clock)):
                    for row in winning_claims:
                        item = claim_evidence(database, row, reference=f"R{len(claims) + 1}", origin="retrieved")
                        if item is None:
                            limitations.add("retrieved_source_changed")
                        else:
                            claims.append(item)
    except (PyMongoError, EmbeddingError, RuntimeError) as error:
        coverage.failed_stage = coverage.failed_stage or stage
        ran_out = isinstance(error, EmbeddingDeadline) or clock() >= deadline
        limitations.add("retrieval_deadline" if ran_out else "claim_selection_failed")
    if clock() >= deadline:
        limitations.add("retrieval_deadline")
    incomplete = limitations - {"unverified_retrieved_passages"}
    if coverage.execution == "completed" and coverage.failed_stage and not claims:
        coverage.status = "failed"
    elif incomplete or (coverage.contextual_only_chunks and not claims):
        coverage.status = "incomplete"
    else:
        coverage.status = "complete" if claims else "empty"
    coverage.claims_selected = len(claims)
    coverage.selected_claims_by_paper = dict(Counter(item.paper_id for item in claims))
    coverage.limitations = sorted(limitations)
    return claims, coverage


def _search(database, config, vectors, deadline, coverage, clock):
    filters = {"embedding_status": "ready", "embedding_model": config.embedding_model,
               "embedding_dimensions": config.embedding_dimensions}
    repository = EmbeddingRepository(database)
    reports, limitations = [], set()
    with stage_time(coverage, "atlas_search", clock):
        for vector in vectors:
            remaining = deadline - clock()
            if remaining <= 0:
                limitations.add("retrieval_deadline")
                break
            coverage.queries_attempted += 1
            try:
                with timeout(remaining):
                    hits = repository.vector_search(vector, config.vector_index, config.top_k,
                                                    config.top_k * config.candidate_multiplier, embedding_filter=filters)
            except (EmbeddingError, PyMongoError, RuntimeError):
                if clock() >= deadline:
                    limitations.add("retrieval_deadline")
                    break
                limitations.add("query_failed")
                continue
            # The index contributes identifiers and rank, not evidence text.
            identities = [(hit["paper_id"], hit["chunk_id"]) for hit in hits[:config.top_k]
                          if isinstance(hit.get("paper_id"), str) and isinstance(hit.get("chunk_id"), str)]
            reports.append((identities, len(hits) >= config.top_k))
    coverage.queries_completed = len(reports)
    coverage.queries_at_limit = sum(at_limit for _, at_limit in reports)
    return reports, limitations


def _trusted_hits(database, mode, ranked, reports, original, config, coverage, limitations):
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
    seen_passages = {(item.paper_id, item.chunk_id, item.page_number, item.quote)
                     for item in original if item.kind == "trusted_claim"}
    pool, duplicates = [], 0
    for group in zip_longest(*(by_chunk[hit] for hit in ranked if hit in by_chunk)):
        for row in group:
            if row is None:
                continue
            passage = (row["paper_id"], row["chunk_id"], row["page_number"], row["supporting_evidence"])
            if row["claim_id"] in seen_ids or passage in seen_passages:
                duplicates += 1
                continue
            pool.append(row)
            seen_ids.add(row["claim_id"])
            seen_passages.add(passage)
    coverage.eligible_chunks = sum(map(len, by_paper.values()))
    coverage.contextual_only_chunks = coverage.eligible_chunks - len(by_chunk)
    coverage.excluded_chunks = len(ranked) - coverage.eligible_chunks
    coverage.claims_considered = len(pool)
    coverage.eligible_claims_by_paper = dict(Counter(row["paper_id"] for row in pool))
    if duplicates:
        coverage.omissions["duplicate_claims"] = duplicates
    if coverage.contextual_only_chunks:
        limitations.add("unverified_retrieved_passages")
    return pool


def _rank_claims(pool, claim_vectors, query_vectors, maximum):
    scored = [(max(cosine_similarity(vector, query) for query in query_vectors), order, row)
              for order, (row, vector) in enumerate(zip(pool, claim_vectors, strict=True))]
    selected, by_paper = [], Counter()
    while scored and len(selected) < maximum:
        best = min(scored, key=lambda entry: (-entry[0], by_paper[entry[2]["paper_id"]], entry[1]))
        scored.remove(best)
        selected.append(best[2])
        by_paper[best[2]["paper_id"]] += 1
    return selected
