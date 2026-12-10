"""Fit the gap request to a fresh quota window while preserving source evidence."""
from copy import deepcopy
import logging

from app.modules.claim_extraction.llm_client import request_token_estimate
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable
from app.modules.research_gap_analysis.llm import generation_request, structured_messages

logger = logging.getLogger("uvicorn.error").getChild("research_gaps")


def _trim_limitation(payload, fits):
    contexts = payload["contexts"]
    # The context builder puts the original claim's own chunk first.
    required = {context["passage_refs"][0] for context in contexts if context["passage_refs"]}
    for context in contexts:
        context.pop("metadata", None)
    for passage in reversed(payload["source_passages"][:]):
        if fits():
            break
        ref = passage["reference"]
        if ref in required:
            continue
        payload["source_passages"].remove(passage)
        for context in contexts:
            context["passage_refs"] = [alias for alias in context["passage_refs"] if alias != ref]


def _source_key(passage):
    return passage["paper_id"], passage["chunk_id"], passage["page_number"]


def _trim_comparison(payload, fits):
    comparisons = payload["comparisons"]
    for comparison in comparisons:
        for field in ("context_hash", "context_version", "prompt_version", "assessment_input_key",
                      "primary_model", "verifier_model"):
            comparison.pop(field, None)
        for source in comparison["sources"]:
            source.get("verification_context", {}).pop("metadata", None)
    if fits():
        return

    for comparison in comparisons:
        sources = comparison["sources"]
        excerpts = {}
        for source in sources:
            excerpts.setdefault(_source_key(source), []).append(source["quote"])
            for passage in source.get("verification_context", {}).get("passages", []):
                if _source_key(passage) == _source_key(source):
                    excerpts[_source_key(source)].append(passage["text"])
        # Keep exact passages with distinct qualifiers and retain both judgments' reasoning.
        for role in ("primary", "secondary"):
            assessment = comparison[role]
            citations = []
            for citation in assessment.get("context_citations", []):
                texts = excerpts.setdefault(_source_key(citation), [])
                if not any(citation["quote"] in text for text in texts):
                    citations.append(citation)
                    texts.append(citation["quote"])
            assessment["context_citations"] = citations
            for field, source in zip(("left_quote", "right_quote"), sources, strict=True):
                if assessment.get(field) and any(assessment[field] in text for text in excerpts[_source_key(source)]):
                    del assessment[field]
    if fits():
        return

    for comparison in comparisons:
        for source in comparison["sources"]:
            context = source.get("verification_context")
            if context is not None:
                context["passages"] = [passage for passage in context["passages"] if _source_key(passage) == _source_key(source)]


def pack_generation_context(settings, instructions, payload, refs, response_format, maximum):
    def estimate(context):
        wire = generation_request(settings, structured_messages(instructions, context), response_format)
        return request_token_estimate(wire, settings.groq_estimated_output_tokens)

    original = estimate(payload)
    if original <= maximum:
        return payload, refs

    packed = deepcopy(payload)

    def fits():
        return estimate(packed) <= maximum

    if "trusted_claims" in packed:
        _trim_limitation(packed, fits)
        refs = {row["reference"]: refs[row["reference"]] for row in packed["trusted_claims"] + packed["source_passages"]}
    else:
        _trim_comparison(packed, fits)
    final = estimate(packed)
    reserve = settings.gap_generation_max_completion_tokens or settings.groq_estimated_output_tokens
    logger.info("Gap context budget before_input_tokens=%d after_input_tokens=%d reserved_completion_tokens=%d "
                "estimated_total_tokens=%d safe_token_budget=%d", original - reserve, final - reserve, reserve, final, maximum)
    if final > maximum:
        raise EvidenceUnavailable("Required gap evidence and completion reserve exceed the safe request token budget.",
                                  "gap_token_budget_exceeded")
    return packed, refs
