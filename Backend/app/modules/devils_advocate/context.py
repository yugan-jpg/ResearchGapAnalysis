"""Pack whole scientific evidence and an explicitly bounded feasibility summary."""

import json
from collections import Counter

from app.modules.devils_advocate import evaluator
from app.modules.devils_advocate.retrieval import claim_window

_FEASIBILITY_FIELDS = ("suggested_methodology", "unknown_requirements", "obstacles", "ethical_considerations",
                       "datasets", "technical_resources", "reasoning")


def _payload_size(payload):
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _source_key(item):
    return item.paper_id, item.chunk_id, item.page_number


def publication_roster(labels, rows, qualifiers):
    """Group admitted citations by publication, regardless of how each was retrieved."""
    references = {}
    for row in rows:
        references.setdefault(row["paper_id"], []).append(row["reference"])
    for ref, row in qualifiers.items():
        references.setdefault(row["paper_id"], []).append(ref)
    return {alias: {"label": labels[alias], "refs": refs} for alias, refs in references.items()}


def shared_source_texts(database, evidence):
    """Read each source with multiple contextual windows once, for exact overlap detection."""
    counts = Counter(_source_key(item) for item in evidence if item.surrounding_text)
    keys = {key for key, count in counts.items() if count > 1}
    if not keys:
        return {}
    rows = database.paper_chunks.find({"chunk_id": {"$in": sorted({key[1] for key in keys})}},
                                     {"paper_id": 1, "chunk_id": 1, "page_number": 1, "text": 1})
    return {key: row["text"] for row in rows if (key := (row["paper_id"], row["chunk_id"], row["page_number"])) in keys
            and isinstance(row.get("text"), str)}


def _prompt_evidence(item, paper_aliases, original_passages, qualifier_links):
    # Citation identifiers, titles and fingerprints are retained in the server-side evidence.
    data = item.model_dump(mode="json", exclude_none=True,
                           exclude={"source_fingerprint", "paper_title", "claim_id", "chunk_id", "comparison_id"})
    data["paper_id"] = paper_aliases[item.paper_id]
    if item.claim_text == item.quote:
        data.pop("claim_text", None)
    passages = original_passages.get(_source_key(item), {})
    refs = list(dict.fromkeys([*qualifier_links.get(item.reference, ()), *passages]))
    if refs:
        data["qualifier_refs"] = refs
    if item.surrounding_text:
        context = " ".join(item.surrounding_text.replace("[quoted span]", item.quote, 1).split())
        if any(context in passage for passage in passages.values()):
            data.pop("surrounding_text")
    return data


def _shared_excerpts(items, rows, texts):
    windows = {}
    for item, row in zip(items, rows, strict=True):
        text = texts.get(_source_key(item))
        if not row.get("surrounding_text") or not text or item.quote not in text:
            continue
        left, right, expected = claim_window(text, item.quote)
        if expected == item.surrounding_text:
            windows.setdefault(_source_key(item), []).append((left, right, row))

    excerpts = {}
    for key, intervals in windows.items():
        clusters = []
        for left, right, row in sorted(intervals, key=lambda interval: interval[:2]):
            if clusters and left < clusters[-1][1]:
                start, end, members = clusters[-1]
                members.append(row)
                clusters[-1] = start, max(end, right), members
            else:
                clusters.append((left, right, [row]))
        for left, right, members in clusters:
            if len(members) < 2:
                continue
            alias = f"X{len(excerpts) + 1}"
            excerpt = texts[key][left:right].strip()
            old = [{"surrounding_text": member["surrounding_text"]} for member in members]
            compact = {"source_excerpts": {alias: excerpt}, "links": [{"context_ref": alias}] * len(members)}
            if _payload_size(compact) < _payload_size(old):
                excerpts[alias] = excerpt
                for member in members:
                    del member["surrounding_text"]
                    member["context_ref"] = alias
    return excerpts


def _prompt_coverage(coverage):
    summary = coverage.model_dump(mode="json", include={"status", "execution", "queries_planned", "queries_completed",
                                                        "limitations"}, exclude_none=True)
    omissions = {key: coverage.omissions[key] for key in ("retrieved_context_budget", "retrieved_surrounding_budget")
                 if coverage.omissions.get(key)}
    if omissions:
        summary["omissions"] = omissions
    return summary


def _include_feasibility(payload, coverage, assessment, over_budget, *, fields=_FEASIBILITY_FIELDS):
    if assessment is None:
        return
    result = assessment.result.model_dump(mode="json")
    summary = {"classification": result["classification"]}
    # Count omitted whole detail items, including dimension-level reasoning.
    total_details = len(result["dimensions"]) + sum(len(result[k]) if isinstance(result[k], list) else 1 for k in _FEASIBILITY_FIELDS)
    del coverage.omissions["feasibility_context_budget"]
    coverage.omissions["feasibility_detail_budget"] = total_details
    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    payload["feasibility"] = summary
    payload["feasibility_status"] = "included"
    if over_budget():
        payload.update(feasibility=None, feasibility_status="omitted_for_budget")
        del coverage.omissions["feasibility_detail_budget"]
        coverage.omissions["feasibility_context_budget"] = 1
        return

    for field in fields:
        values = result[field]
        if isinstance(values, list):
            summary[field] = []
            for item in values:
                summary[field].append(item)
                if over_budget():
                    summary[field].pop()
                else:
                    coverage.omissions["feasibility_detail_budget"] -= 1
            if not summary[field]:
                del summary[field]
        else:
            summary[field] = values
            if over_budget():
                del summary[field]
            else:
                coverage.omissions["feasibility_detail_budget"] -= 1

    dimensions = {}
    for name, item in result["dimensions"].items():
        dimensions.setdefault(item["status"], []).append(name)
    summary["dimensions_by_status"] = dimensions
    if over_budget():
        del summary["dimensions_by_status"]
        coverage.omissions["feasibility_detail_budget"] += len(result["dimensions"])


def bounded_payload(prepared, config, retrieved, coverage, *, transport=None, source_texts=None, publications=(), debate=False):
    gap, required = prepared.gap, prepared.evidence
    passages = {}
    for item in required:
        if item.kind == "source_context":
            key = _source_key(item)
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
        "research_question": gap.research_question,
        "gap_category": gap.primary_category.value, "scope_limitations": gap.scope_limitations,
        "proposed_observation": gap.limitation_analysis.observable_outcome if gap.limitation_analysis else None,
        "original_premises": premises,
        "feasibility": None, "feasibility_status": "omitted_for_budget" if prepared.feasibility else "unavailable",
    }
    if gap.unresolved_question != gap.research_question:
        payload["unresolved_question"] = gap.unresolved_question
    paper_ids = dict.fromkeys(item.paper_id for item in [*required, *retrieved])
    aliases = {paper_id: f"D{i}" for i, paper_id in enumerate(paper_ids, 1)}
    if debate:
        original_papers = {item.paper_id for item in required}
        labels = {alias: f"{'Candidate' if paper_id in original_papers else 'Retrieved'} publication {paper_id}"
                  for paper_id, alias in aliases.items()}
        labels.update({aliases[item.paper_id]: item.paper_title for item in [*required, *retrieved] if item.paper_title})
    if passages:
        payload["qualifier_passages"] = {
            item.reference: {"paper_id": aliases[item.paper_id], "page_number": item.page_number, "quote": item.quote}
            for item in required if item.kind == "source_context"
        }
    without_surroundings = set()

    def render_evidence(items):
        claims = [item for item in items if item.kind == "trusted_claim"]
        rows = [_prompt_evidence(item, aliases, passages, prepared.qualifier_refs) for item in claims]
        omitted = 0
        for row in rows:
            if row["reference"] in without_surroundings and row.pop("surrounding_text", None) is not None:
                omitted += 1
        if omitted:
            coverage.omissions["retrieved_surrounding_budget"] = omitted
        else:
            coverage.omissions.pop("retrieved_surrounding_budget", None)
        payload["evidence"] = rows
        if debate:
            payload["publications"] = publication_roster(labels, rows, payload.get("qualifier_passages", {}))
        else:
            payload["paper_titles"] = {aliases[item.paper_id]: item.paper_title for item in items if item.paper_title}
        excerpts = _shared_excerpts(claims, rows, source_texts or {})
        papers = {item.paper_id for item in items}
        groups = [[aliases[paper] for paper in group if paper in papers] for group in publications]
        for key, value in (("source_excerpts", excerpts), ("publication_groups", [group for group in groups if len(group) > 1])):
            if value:
                payload[key] = value
            else:
                payload.pop(key, None)

    render_evidence(required)
    search_status = coverage.status
    if retrieved:
        coverage.omissions["retrieved_context_budget"] = len(retrieved)
        coverage.limitations.append("critic_context_budget")
        coverage.status = "incomplete"
    if prepared.feasibility is not None:
        coverage.omissions["feasibility_context_budget"] = 1
    token_budget = evaluator.safe_token_budget(transport) if transport is not None else None

    def over_budget():
        payload["retrieval_coverage"] = _prompt_coverage(coverage)
        if _payload_size(payload) > config.context_bytes:
            return "critic_context_budget"
        if token_budget is not None:
            request = evaluator.request_size(transport, payload)
            if request["estimated_total_tokens"] > token_budget:
                return "critic_token_budget"
        return None

    if limit := over_budget():
        coverage.status = "failed" if search_status == "failed" else "incomplete"
        coverage.omissions["required_original_context_budget"] = len(required)
        if limit not in coverage.limitations:
            coverage.limitations.append(limit)
        return None, [], coverage, payload["feasibility_status"]

    def admit_retrieved():
        included = required.copy()
        coverage.included_claims = 0
        coverage.omissions["retrieved_context_budget"] = len(retrieved)
        for item in retrieved:
            included.append(item)
            render_evidence(included)
            coverage.included_claims += 1
            coverage.omissions["retrieved_context_budget"] -= 1
            if over_budget():
                included.pop()
                coverage.included_claims -= 1
                coverage.omissions["retrieved_context_budget"] += 1
        return included

    # Try all full ranked windows first. Under pressure, favor exact trusted findings over
    # neighboring text and restore as many whole windows as the remaining budget permits.
    included = admit_retrieved() if retrieved else required
    retried_packing = bool(coverage.omissions.get("retrieved_context_budget"))
    if retried_packing:
        without_surroundings.update(item.reference for item in retrieved if item.surrounding_text)
        included = admit_retrieved()
        render_evidence(included)
        _include_feasibility(payload, coverage, prepared.feasibility, over_budget,
                             fields=("suggested_methodology", "unknown_requirements"))
        for item in included:
            if item.reference in without_surroundings:
                without_surroundings.remove(item.reference)
                render_evidence(included)
                if over_budget():
                    without_surroundings.add(item.reference)
    render_evidence(included)

    if retrieved and not coverage.omissions["retrieved_context_budget"]:
        del coverage.omissions["retrieved_context_budget"]
        if not coverage.omissions.get("retrieved_surrounding_budget"):
            coverage.limitations.remove("critic_context_budget")
            coverage.status = search_status
    if not retried_packing:
        _include_feasibility(payload, coverage, prepared.feasibility, over_budget)
    payload["retrieval_coverage"] = _prompt_coverage(coverage)
    return payload, included, coverage, payload["feasibility_status"]
