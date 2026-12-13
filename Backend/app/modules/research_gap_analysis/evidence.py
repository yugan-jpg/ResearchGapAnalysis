"""Obtain Phase 7 evidence only through the established trust interfaces."""
import json

from app.modules.claim_extraction.selection import trusted_claims
from app.modules.contradiction_detection.repository import ComparisonRepository, _digest
from app.schemas.comparisons import ComparisonContext


def comparison_gap_bases(comparison, sources):
    """A verified comparison can justify considering a question within its scope."""
    relationship = comparison["relationship"]
    bases = set()
    if relationship == "direct_contradiction":
        bases.add("direct_contradiction")
    verified_mismatches = set(comparison.get("mismatch_types", [])).intersection(
        comparison["primary"]["mismatch_types"], comparison["secondary"]["mismatch_types"],
    )
    if verified_mismatches or relationship == "partial_contradiction":
        bases.add("supported_mismatch")
    if any(source["category"] in {"limitation", "uncertainty", "future_research"}
           for source in sources):
        bases.add("documented_limitation")
    return bases


class EvidenceUnavailable(ValueError):
    def __init__(self, message, reason="no_eligible_evidence"):
        super().__init__(message)
        self.reason = reason


def _payload_size(payload):
    return len(json.dumps(payload, ensure_ascii=True).encode("utf-8"))


def _add_verified_context(payload, snapshots, maximum_bytes):
    """Add whole, source-addressed passages in pairs, keeping the base citations intact."""
    for comparison in payload["comparisons"]:
        for source in comparison["sources"]:
            source["verification_context"] = {"metadata": {}, "passages": []}
        if _payload_size(payload) > maximum_bytes:
            for source in comparison["sources"]:
                del source["verification_context"]

    # Give each pair its own source passages before adding neighboring passages.
    for position in range(max(len(side["passages"]) for snapshot in snapshots for side in snapshot.values())):
        for comparison, snapshot in zip(payload["comparisons"], snapshots, strict=True):
            added = []
            for source, side in zip(comparison["sources"], ("left", "right"), strict=True):
                context = source.get("verification_context")
                passages = snapshot[side]["passages"]
                if context is not None and position < len(passages):
                    context["passages"].append(passages[position])
                    added.append(context["passages"])
            if added and _payload_size(payload) > maximum_bytes:
                for passages in added:
                    passages.pop()

    for comparison, snapshot in zip(payload["comparisons"], snapshots, strict=True):
        contexts = [source.get("verification_context") for source in comparison["sources"]]
        if any(context is None for context in contexts):
            continue
        for context, side in zip(contexts, ("left", "right"), strict=True):
            context["metadata"] = snapshot[side]["metadata"]
        if _payload_size(payload) > maximum_bytes:
            for context in contexts:
                context["metadata"] = {}


def select_evidence(database, settings, comparison_ids, mode, *, for_generation=False):
    ids = sorted(set(comparison_ids))
    if not ids or len(ids) != len(comparison_ids) or len(ids) > settings.gap_max_comparisons:
        raise EvidenceUnavailable("Select a bounded set of distinct comparisons.", "invalid_evidence_selection")
    repo = ComparisonRepository(database, settings)
    stale_ids = set()
    rows = repo.eligible_comparisons(provenance_mode=mode, comparison_ids=ids, limit=len(ids), stale_ids=stale_ids)
    if {row["comparison_id"] for row in rows} != set(ids):
        if stale_ids:
            raise EvidenceUnavailable("One or more selected comparisons have stale evidence.", "stale_evidence")
        raise EvidenceUnavailable("One or more comparisons are unavailable, stale, or ineligible.")
    references, comparisons = {}, []
    for i, row in enumerate(sorted(rows, key=lambda r: r["comparison_id"])):
        details = {"comparison_id": row["comparison_id"], "relationship": row["relationship"],
                   "mismatch_types": row.get("mismatch_types", []), "context_hash": row["context_hash"],
                   "context_version": row.get("context_version"), "prompt_version": row.get("prompt_version"),
                   "assessment_input_key": row.get("assessment_input_key"),
                   "primary_model": row.get("primary_model"), "verifier_model": row.get("verifier_model"),
                   "primary": row["primary"], "secondary": row["secondary"], "sources": []}
        for side_index, side in enumerate(("left", "right")):
            source = row[side]
            claims, _, _ = trusted_claims(database, paper_id=source["paper_id"], claim_ids=[source["claim_id"]],
                                          limit=1, provenance_mode=mode)
            if len(claims) != 1 or any(claims[0].get(k) != source.get(k) for k in
                                       ("paper_id", "claim_id", "chunk_id", "page_number", "claim_text", "category", "supporting_evidence")):
                raise EvidenceUnavailable("A comparison claim is no longer trusted or has changed.", "stale_evidence")
            ref = f"C{i + 1}{'L' if side_index == 0 else 'R'}"
            citation = {"reference": ref, "comparison_id": row["comparison_id"], "paper_id": source["paper_id"],
                        "claim_id": source["claim_id"], "chunk_id": source["chunk_id"],
                        "page_number": source["page_number"], "quote": source["supporting_evidence"]}
            references[ref] = citation
            details["sources"].append({**citation, "claim_text": source["claim_text"], "category": source["category"]})
        comparisons.append(details)
    payload = {"provenance_mode": mode, "comparisons": comparisons}
    # Existing candidates depend on this fingerprint format. It already includes
    # each validated Phase 6 context hash, which covers the supplemental passages.
    fingerprint = _digest(payload)
    if for_generation:
        payload["maximum_candidates"] = settings.gap_max_candidates
    if _payload_size(payload) > settings.gap_max_evidence_bytes:
        raise EvidenceUnavailable("Selected comparison evidence exceeds the configured context budget.",
                                  "evidence_budget_exceeded")
    if for_generation:
        snapshots = [ComparisonContext.model_validate(row["context"]).model_dump(mode="json")
                     for row in sorted(rows, key=lambda row: row["comparison_id"])]
        _add_verified_context(payload, snapshots, settings.gap_max_evidence_bytes)
    return payload, references, fingerprint
