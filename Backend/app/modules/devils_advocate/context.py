"""Pack whole scientific evidence and an explicitly bounded feasibility summary."""

from app.modules.devils_advocate import evaluator
from app.modules.research_gap_analysis.evidence import _payload_size


def _prompt_evidence(item, original_passages, qualifier_links):
    # Citation identifiers, titles and fingerprints are retained in the server-side evidence.
    data = item.model_dump(mode="json", exclude_none=True,
                           exclude={"source_fingerprint", "paper_title", "claim_id", "chunk_id", "comparison_id"})
    if item.claim_text == item.quote:
        data.pop("claim_text", None)
    if item.kind == "trusted_claim":
        citation = (item.paper_id, item.chunk_id, item.page_number)
        passages = original_passages.get(citation, {})
        refs = list(dict.fromkeys([*qualifier_links.get(item.reference, ()), *passages]))
        if refs:
            data["qualifier_refs"] = refs
        if item.surrounding_text:
            context = " ".join(item.surrounding_text.replace("[quoted span]", item.quote, 1).split())
            if any(context in passage for passage in passages.values()):
                data.pop("surrounding_text")
    return data


def _prompt_coverage(coverage):
    return coverage.model_dump(mode="json", exclude={"stage_ms", "embedding_before", "embedding_after",
                                                      "eligible_claims_by_paper", "selected_claims_by_paper"},
                               exclude_none=True)


def _include_feasibility(payload, coverage, assessment, maximum, over_budget):
    if assessment is None:
        return
    result = assessment.result.model_dump(mode="json")
    summary = {"assessment_id": assessment.assessment_id, "classification": result["classification"],
               "dimension_statuses": {name: item["status"] for name, item in result["dimensions"].items()}}
    priority = ("unknown_requirements", "obstacles", "suggested_methodology", "ethical_considerations",
                "datasets", "technical_resources", "reasoning")
    # Count omitted whole detail items, including dimension-level reasoning.
    total_details = len(result["dimensions"]) + sum(len(result[k]) if isinstance(result[k], list) else 1 for k in priority)
    del coverage.omissions["feasibility_context_budget"]
    coverage.omissions["feasibility_detail_budget"] = total_details
    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    payload["feasibility"] = summary
    payload["feasibility_status"] = "included"
    share = maximum // 5
    if over_budget() or _payload_size(summary) > share:
        payload.update(feasibility=None, feasibility_status="omitted_for_budget")
        del coverage.omissions["feasibility_detail_budget"]
        coverage.omissions["feasibility_context_budget"] = 1
        return

    for field in priority:
        values = result[field]
        if isinstance(values, list):
            summary[field] = []
            for item in values:
                summary[field].append(item)
                if _payload_size(summary) > share or over_budget():
                    summary[field].pop()
                else:
                    coverage.omissions["feasibility_detail_budget"] -= 1
            if not summary[field]:
                del summary[field]
        else:
            summary[field] = values
            if _payload_size(summary) > share or over_budget():
                del summary[field]
            else:
                coverage.omissions["feasibility_detail_budget"] -= 1


def bounded_payload(prepared, config, retrieved, coverage, *, transport=None):
    gap, required = prepared.gap, prepared.evidence
    passages = {}
    for item in required:
        if item.kind == "source_context":
            key = (item.paper_id, item.chunk_id, item.page_number)
            passages.setdefault(key, {})[item.reference] = " ".join(item.quote.split())
    trusted = {item.reference: item for item in required if item.kind == "trusted_claim"}
    premises = {}
    for identifier, text in prepared.premises.items():
        source_refs = prepared.premise_sources.get(identifier, [])
        matches = [ref for ref in source_refs if ref in trusted and trusted[ref].quote == text]
        if len(matches) == 1:
            premises[identifier] = {"quote_from": matches[0], "source_refs": source_refs}
        elif source_refs:
            premises[identifier] = {"text": text, "source_refs": source_refs}
        else:
            premises[identifier] = text
    payload = {
        "provenance_mode": gap.provenance_mode, "discovery_pathway": gap.discovery_pathway,
        "research_question": gap.research_question, "unresolved_question": gap.unresolved_question,
        "gap_category": gap.primary_category.value, "scope_limitations": gap.scope_limitations,
        "proposed_observation": gap.limitation_analysis.observable_outcome if gap.limitation_analysis else None,
        "original_premises": premises,
        "evidence": [_prompt_evidence(item, passages, prepared.qualifier_refs) for item in required],
        "paper_titles": {item.paper_id: item.paper_title for item in required if item.paper_title},
        "feasibility": None, "feasibility_status": "omitted_for_budget" if prepared.feasibility else "unavailable",
    }
    search_status = coverage.status
    if retrieved:
        coverage.omissions["retrieved_context_budget"] = len(retrieved)
        coverage.limitations.append("critic_context_budget")
        coverage.status = "incomplete"
    if prepared.feasibility is not None:
        coverage.omissions["feasibility_context_budget"] = 1
    token_budget = evaluator.safe_token_budget(transport) if transport is not None else None

    def over_budget():
        if _payload_size(payload) > config.context_bytes:
            return "critic_context_budget"
        if token_budget is not None:
            request = evaluator.request_size(transport, prepared.premises, payload)
            if request["estimated_total_tokens"] > token_budget:
                return "critic_token_budget"
        return None

    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    if limit := over_budget():
        coverage.status = "failed" if search_status == "failed" else "incomplete"
        coverage.omissions["required_original_context_budget"] = len(required)
        if limit not in coverage.limitations:
            coverage.limitations.append(limit)
        return None, [], coverage, payload["feasibility_status"]

    # Admit counterevidence before optional feasibility. Preserve the full original pack.
    included = required.copy()
    for item in retrieved:
        added_title = item.paper_title and item.paper_id not in payload["paper_titles"]
        if added_title:
            payload["paper_titles"][item.paper_id] = item.paper_title
        payload["evidence"].append(_prompt_evidence(item, passages, prepared.qualifier_refs))
        coverage.included_claims += 1
        coverage.omissions["retrieved_context_budget"] -= 1
        payload["retrieval_coverage"] = _prompt_coverage(coverage)
        if not over_budget():
            included.append(item)
        else:
            payload["evidence"].pop()
            if added_title:
                del payload["paper_titles"][item.paper_id]
            coverage.included_claims -= 1
            coverage.omissions["retrieved_context_budget"] += 1

    if retrieved and not coverage.omissions["retrieved_context_budget"]:
        del coverage.omissions["retrieved_context_budget"]
        coverage.limitations.remove("critic_context_budget")
        coverage.status = search_status
    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    _include_feasibility(payload, coverage, prepared.feasibility, config.context_bytes, over_budget)
    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    return payload, included, coverage, payload["feasibility_status"]
