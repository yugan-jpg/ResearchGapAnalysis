import json
from types import SimpleNamespace

import mongomock
import pytest

from app.modules.claim_extraction.errors import ClaimResponseValidationError, LLMConfigurationError
from app.modules.contradiction_detection.context import build_context, context_hash
from app.modules.contradiction_detection.evaluator import PairEvaluator
from app.schemas.comparisons import Candidate, ClaimSource


def fixture_data():
    db = mongomock.MongoClient().context
    parts = []
    for i in range(2):
        pid, cid = f"p{i}", f"c{i}"
        quote = f"Study {i} measured memory."
        claim = ClaimSource(claim_id=cid, paper_id=pid, chunk_id=cid, page_number=2,
                            claim_text=quote, category="finding", supporting_evidence=quote)
        parts.append(claim)
        db.papers.insert_one({"paper_id": pid, **({"metadata": {"title": "A study", "author": "Researcher"}} if i == 0 else {})})
        db.paper_chunks.insert_many([
            {"paper_id": pid, "chunk_id": cid, "page_number": 2, "chunk_index": 1,
             "text": "Background. " + quote + " Adults aged 20–25 were studied."},
            {"paper_id": pid, "chunk_id": f"neighbor{i}", "page_number": 1, "chunk_index": 0,
             "text": "Participants were assigned randomly."},
        ])
    return db, Candidate(left=parts[0], right=parts[1], similarity_score=0.8, structural_signals={})


def size(data):
    return len(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode())


def test_context_has_metadata_original_and_neighbors_with_provenance():
    db, pair = fixture_data()
    settings = SimpleNamespace(comparison_context_side_bytes=5000, comparison_context_total_bytes=10000)
    context = build_context(db, pair, settings)
    assert context.left.metadata["title"] == "A study" and context.right.metadata == {}
    assert context.left.claim.supporting_evidence in context.left.passages[0].text
    assert [(p.chunk_id, p.page_number) for p in context.left.passages] == [("c0", 2), ("neighbor0", 1)]
    assert context.left.passages[1].text == "Participants were assigned randomly."
    assert context_hash(context) == context_hash(build_context(db, pair, settings))
    db.paper_chunks.update_one({"chunk_id": "neighbor0"}, {"$set": {"text": "Changed context."}})
    assert context_hash(context) != context_hash(build_context(db, pair, settings))


def test_budgets_bound_serialized_context_and_keep_exact_evidence():
    db, pair = fixture_data()
    for cid in ("c0", "c1"):
        db.paper_chunks.update_one({"chunk_id": cid}, {"$set": {"text": "あ" * 500 + f"Study {cid[-1]} measured memory." + "b" * 500}})
    settings = SimpleNamespace(comparison_context_side_bytes=600, comparison_context_total_bytes=1200)
    result = build_context(db, pair, settings)
    assert size(result.model_dump(mode="json")) <= 1200
    for side in (result.left, result.right):
        assert size(side.model_dump(mode="json")) <= 600
        assert side.claim.supporting_evidence in side.passages[0].text
    with pytest.raises(LLMConfigurationError, match="budget"):
        build_context(db, pair, SimpleNamespace(comparison_context_side_bytes=20, comparison_context_total_bytes=40))


def test_context_citation_requires_real_text_and_both_papers(caplog):
    db, pair = fixture_data()
    context = build_context(db, pair, SimpleNamespace(comparison_context_side_bytes=5000, comparison_context_total_bytes=10000))
    result = {"relationship": "contextual_differences", "mismatch_types": ["population_context"],
              "explanation": "Different contexts are reported.", "comparable_scope": False,
              "left_quote": pair.left.supporting_evidence, "right_quote": pair.right.supporting_evidence,
              "context_citations": [{"paper_id": f"p{i}", "chunk_id": f"neighbor{i}", "page_number": 1,
                                     "quote": "assigned randomly"} for i in range(2)]}
    assert PairEvaluator._parse(json.dumps(result), pair, context).context_citations
    result["context_citations"][1]["page_number"] = 2
    with pytest.raises(ClaimResponseValidationError, match="absent"):
        PairEvaluator._parse(json.dumps(result), pair, context)
    assert "stage=context_citation" in caplog.text
    result["context_citations"].pop()
    with pytest.raises(ClaimResponseValidationError, match="both papers"):
        PairEvaluator._parse(json.dumps(result), pair, context)
    assert "stage=missing_citations_for_both_papers" in caplog.text
    assert "assigned randomly" not in caplog.text
