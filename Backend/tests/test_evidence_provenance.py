from datetime import datetime, timezone

import mongomock

from app.modules.claim_extraction.selection import eligible_claims, trusted_claims
from scripts.migrate_paper_provenance import KNOWN_SYNTHETIC, classify


def test_provenance_migration_is_guarded_audited_and_idempotent():
    db = mongomock.MongoClient().provenance
    (first, filename), (second, other_filename) = KNOWN_SYNTHETIC.items()
    db.papers.insert_many([
        {"paper_id": first, "original_filename": filename},
        {"paper_id": second, "original_filename": "different.pdf"},
        {"paper_id": "historical", "original_filename": "real.pdf"},
    ])
    targets = [(first, filename, "synthetic"), (second, other_filename, "synthetic")]
    preview = classify(db, targets, reason="reviewed", only_unclassified=True)
    assert (preview["planned"], preview["applied"], preview["skipped"]) == (1, 0, 1)
    assert "provenance" not in db.papers.find_one({"paper_id": first})
    assert classify(db, targets, reason="reviewed", only_unclassified=True, apply=True)["applied"] == 1
    assert classify(db, targets, reason="reviewed", only_unclassified=True, apply=True)["applied"] == 0
    paper = db.papers.find_one({"paper_id": first})
    assert paper["provenance"] == "synthetic" and len(paper["provenance_history"]) == 1
    assert "provenance" not in db.papers.find_one({"paper_id": "historical"})
    classify(db, [("historical", "real.pdf", "unknown")], reason="initialize", apply=True)
    assert db.papers.find_one({"paper_id": "historical"})["provenance"] == "unknown"
    classify(db, [("historical", "real.pdf", "genuine")], reason="reviewed paper", apply=True)
    assert len(db.papers.find_one({"paper_id": "historical"})["provenance_history"]) == 2


def test_trusted_selection_requires_explicit_paper_provenance_and_factual_acceptance():
    db = mongomock.MongoClient().provenance
    for paper_id, provenance in [("real", "genuine"), ("test", "synthetic"), ("unknown", "unknown"), ("legacy", None)]:
        db.papers.insert_one({"paper_id": paper_id, **({"provenance": provenance} if provenance else {})})
        text = "A study reported an observed effect."
        db.paper_chunks.insert_one({"paper_id": paper_id, "chunk_id": paper_id, "page_number": 1, "text": text})
        db.research_claims.insert_one({"paper_id": paper_id, "claim_id": paper_id, "chunk_id": paper_id,
            "page_number": 1, "claim_text": text, "supporting_evidence": text, "category": "finding",
            "verification_status": "accepted", "verification_verdict": "accepted", "factual_verdict": "accepted",
            "verified_at": datetime.now(timezone.utc), "verifier_model": "verifier", "evidence_supported": True,
            "numerical_consistency": True, "completeness": True, "category_correct": True})
    assert [r["claim_id"] for r in eligible_claims(db, ["real", "test", "unknown", "legacy"])] == ["real"]
    assert [r["claim_id"] for r in eligible_claims(db, ["real", "test"], provenance_mode="synthetic")] == ["test"]
    db.research_claims.update_one({"claim_id": "real"}, {"$set": {"factual_verdict": "rejected"}})
    assert eligible_claims(db, ["real"]) == []
    assert trusted_claims(db, paper_id="real")[0] == []
