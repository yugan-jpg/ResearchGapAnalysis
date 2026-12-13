"""Validate advisory reviews and resolve their references to indexed evidence."""

import json
import re

from pydantic import ValidationError

from app.modules.research_gap_analysis.llm import ScientificValidationError
from app.schemas.devils_advocate import (
    DIAGNOSTIC_ALIAS_PATTERN, MAX_CRITIC_VIOLATIONS, MAX_DIAGNOSTIC_ALIASES, CriticOutput,
    CriticReviewDetails, CriticReviewResult, CriticReviewStatement, CriticViolation,
)

_VERDICTS = {"worth_exploring": "supported", "revise": "requires_revision", "insufficient_evidence": "insufficient_evidence"}


class CriticValidationError(ScientificValidationError):
    def __init__(self, rule, field, *, subtype=None, entries=(), count=0):
        super().__init__(rule, "Return an advisory review using the provided evidence aliases.", field_path=field)
        self.subtype = subtype
        self.structural = subtype is not None
        self.entries = list(entries)
        self.count = count


class _Issues:
    def __init__(self):
        self.entries = []
        self.count = 0

    def add(self, rule, field, **details):
        self.count += 1
        if len(self.entries) < MAX_CRITIC_VIOLATIONS:
            self.entries.append(CriticViolation(rule=rule, field=field, **details))

    def check(self, subtype=None):
        if self.count:
            first = self.entries[0]
            raise CriticValidationError(first.rule, first.field, subtype=subtype, entries=self.entries, count=self.count)


class _ObjectPairs(list):
    """Keep JSON objects distinct from arrays without discarding repeated keys."""


def _check_keys(node, path, fields, issues):
    if isinstance(node, _ObjectPairs):
        seen = {}
        for index, (key, value) in enumerate(node):
            label = key if key in fields else "<key>"
            field = f"{path}.{label}" if path else label
            if key in seen:
                issues.add("duplicate_json_key", field, duplicate_positions=[seen[key], index])
            else:
                seen[key] = index
            _check_keys(value, field, fields, issues)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _check_keys(child, f"{path}.{index}" if path else str(index), fields, issues)


def parse_response(raw, schema, *, allow_output_wrapper=False):
    """Reject duplicate keys and sanitize structural error locations."""
    fields = {key for node in (schema, *schema.get("$defs", {}).values()) for key in node.get("properties", {})}
    issues = _Issues()
    try:
        pairs = json.loads(raw, object_pairs_hook=_ObjectPairs)
        wrapped = (allow_output_wrapper and isinstance(pairs, _ObjectPairs) and len(pairs) == 1
                   and pairs[0][0] == "output" and isinstance(pairs[0][1], _ObjectPairs))
        _check_keys(pairs[0][1] if wrapped else pairs, "", fields, issues)
    except (ValueError, RecursionError, TypeError):
        raise CriticValidationError("malformed_provider_response", "<root>", subtype="invalid_json") from None
    issues.check("duplicate_key")
    try:
        if wrapped:
            return CriticOutput.model_validate(json.loads(raw)["output"])
        return CriticOutput.model_validate_json(raw)
    except ValidationError as error:
        entry = error.errors(include_input=False, include_context=False, include_url=False)[0]
        kind = entry["type"]
        subtype = {"missing": "missing", "extra_forbidden": "extra", "literal_error": "enum",
                   "json_invalid": "invalid_json"}.get(kind, "type")
        if kind.endswith(("too_short", "too_long")):
            subtype = "bounds"
        location = ".".join(str(part) if isinstance(part, int) or part in fields else "<key>" for part in entry["loc"])
        rule = "malformed_provider_response" if subtype == "invalid_json" else "response_schema_rejected"
        raise CriticValidationError(rule, location or "<root>", subtype=subtype) from None


def prompt_alias_kinds(payload):
    """Identify non-citable aliases shown in the request."""
    rows = [*payload["evidence"], *payload.get("qualifier_passages", {}).values()]
    return {**{item["paper_id"]: "paper_alias" for item in rows},
            **{alias: "shared_excerpt" for alias in payload.get("source_excerpts", {})},
            **{alias: "premise_id" for alias in payload.get("original_premises", {})}}


def _check_refs(issues, path, refs, allowed, context_aliases):
    unexpected = [(index, ref) for index, ref in enumerate(refs) if ref not in allowed]
    if not unexpected:
        return
    aliases = []
    for position, ref in unexpected:
        if not re.fullmatch(DIAGNOSTIC_ALIAS_PATTERN, ref):
            continue
        kind = context_aliases.get(ref)
        if kind is None:
            upper = ref.upper()
            kind = "case_variant" if upper in allowed or upper in context_aliases else "unissued_alias"
        aliases.append({"position": position, "alias": ref, "kind": kind})
        if len(aliases) >= MAX_DIAGNOSTIC_ALIASES:
            break
    issues.add("invalid_evidence_reference", path, unexpected_reference_count=len(unexpected), unexpected_aliases=aliases,
               unreported_reference_count=len(unexpected) - len(aliases))


def _statement(note, contextual):
    refs = dict.fromkeys(note.refs)
    evidence_refs = [ref for ref in refs if ref not in contextual]
    context_refs = [ref for ref in refs if ref in contextual]
    basis = "logical_reasoning"
    if evidence_refs:
        basis = "evidence"
    elif context_refs:
        basis = "contextual_evidence"
    return CriticReviewStatement(basis=basis, rationale=note.rationale,
                                evidence_refs=evidence_refs, context_refs=context_refs)


def resolve(output, evidence, *, qualifier_refs, publication_groups, payload):
    issues = _Issues()
    available_claims = {item.reference for item in evidence if item.kind == "trusted_claim"}
    available_context = {item.reference for item in evidence if item.kind == "source_context"}
    trusted = available_claims.intersection(row["reference"] for row in payload["evidence"])
    contextual = available_context.intersection(payload.get("qualifier_passages", {}))
    context_aliases = {**prompt_alias_kinds(payload), **dict.fromkeys(available_context, "qualifier_passage")}
    allowed = trusted | contextual
    _check_refs(issues, "summary.refs", output.summary.refs, allowed, context_aliases)
    for index, note in enumerate(output.concerns):
        _check_refs(issues, f"concerns.{index}.refs", note.refs, allowed, context_aliases)
    issues.check()

    return CriticReviewResult(
        verdict=_VERDICTS[output.recommendation], verdict_reason=_statement(output.summary, contextual),
        concerns=[_statement(note, contextual) for note in output.concerns], recommended_revisions=output.improvements,
    ), CriticReviewDetails(qualifier_refs=qualifier_refs, publication_groups=publication_groups)
