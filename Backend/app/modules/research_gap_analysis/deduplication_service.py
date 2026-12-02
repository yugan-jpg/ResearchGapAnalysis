"""Compare saved questions without changing candidates or their evidence identity."""

from pydantic import ValidationError

from app.modules.embeddings.service import LocalEmbeddingService, cosine_similarity
from app.modules.research_gap_analysis.deduplication import classify_questions, normalize_question
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable
from app.modules.research_gap_analysis.service import gap_current
from app.schemas.research_gaps import GapDedupMatch, GapDeduplication, GapRecord


def _current_record(database, settings, row):
    try:
        return GapRecord.model_validate(row) if gap_current(database, settings, row) else None
    except ValidationError:
        return None


def _scope(gap):
    if gap.limitation_analysis is None:
        return gap.scope_limitations
    return [*gap.scope_limitations, f"Outcome: {gap.limitation_analysis.observable_outcome}"]


def screen_saved_questions(database, settings, embedder: LocalEmbeddingService, gap_id, mode, scope, after,
                           limit) -> GapDeduplication | None:
    """Screen one bounded page, including distinct peers and excluding stale evidence."""
    collection = database.research_gaps
    source_row = collection.find_one({"gap_id": gap_id, "provenance_mode": mode})
    if source_row is None:
        return None
    source = _current_record(database, settings, source_row)
    if source is None:
        raise EvidenceUnavailable("The selected candidate is not current.", "stale_evidence")

    cursor = {"$ne": source_row["_id"]}
    if after is not None:
        cursor["$gt"] = after
    query = {"provenance_mode": mode, "status": "candidate", "_id": cursor}
    if scope == "same_run":
        query["generation_key"] = source.generation_key
    elif scope == "other_runs":
        query["generation_key"] = {"$ne": source.generation_key}
    rows = list(collection.find(query).sort("_id", 1).limit(limit + 1))
    next_after = rows[limit - 1]["_id"] if len(rows) > limit else None

    peers = []
    source_text = normalize_question(source.research_question)
    for row in rows[:limit]:
        if (peer := _current_record(database, settings, row)) is not None:
            peers.append((row, peer, normalize_question(peer.research_question)))

    other_texts = list(dict.fromkeys(text for _, _, text in peers if text != source_text))
    vectors = {}
    if other_texts:
        texts = [source_text, *other_texts]
        vectors = dict(zip(texts, embedder.embed_texts(texts), strict=True))
        if _current_record(database, settings, source_row) is None:
            raise EvidenceUnavailable("The selected evidence changed during deduplication.", "stale_evidence")

    matches = []
    related = settings.gap_dedup_related_threshold
    potential = settings.gap_dedup_potential_threshold
    for row, peer, peer_text in peers:
        if other_texts and _current_record(database, settings, row) is None:
            continue
        similarity = 1.0 if peer_text == source_text else cosine_similarity(vectors[source_text], vectors[peer_text])
        relation = classify_questions(source.research_question, peer.research_question, similarity,
                                      related_threshold=related, potential_threshold=potential,
                                      left_scope=_scope(source), right_scope=_scope(peer))
        matches.append(GapDedupMatch(gap_id=peer.gap_id, research_question=peer.research_question,
                                    same_generation_run=peer.generation_key == source.generation_key,
                                    relation=relation, cosine_similarity=similarity))

    return GapDeduplication(gap_id=source.gap_id, provenance_mode=mode,
                            embedding_model_name=settings.embedding_model_name, related_threshold=related,
                            potential_threshold=potential, matches=matches,
                            skipped_unavailable=min(len(rows), limit) - len(matches), next_after=next_after)
