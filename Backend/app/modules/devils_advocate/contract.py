"""Resolve V4 scientific judgments against server-owned evidence and derive the verdict."""

import json
import re

from pydantic import ValidationError

from app.modules.research_gap_analysis.llm import ScientificValidationError
from app.schemas.devils_advocate import (
    DIAGNOSTIC_ALIAS_PATTERN, MAX_CRITIC_VIOLATIONS, MAX_DIAGNOSTIC_ALIASES, CriticOutput, CriticResult,
    CriticV4Details, CriticViolation, PremiseAssessment,
)

# A limitation can ground a scope judgment, but lacks the direct result required to refute it.
PRIMARY_ROLES = {"primary_experimental", "primary_observational", "primary_qualitative",
                 "primary_theoretical", "primary_methodological"}
SUPPORT_ROLES = PRIMARY_ROLES | {"study_methods", "study_limitation"}
OBJECTION_KINDS = {"counterevidence": "contrary_evidence", "prior_work": "already_addressed",
                   "design": "scientific_scope_or_design", "blocker": "missing_evidence"}
ISSUE_IMPACTS = {"counterevidence": {"decisive", "repairable"}, "prior_work": {"decisive", "repairable", "context"},
                 "design": {"decisive", "repairable"}, "blocker": {"unresolved"}, "alternative": {"context"}}


class CriticValidationError(ScientificValidationError):
    def __init__(self, rule, field, *, subtype=None, entries=(), count=0):
        super().__init__(rule, "Return judgments satisfying the critic contract.", field_path=field)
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


def _safe_key(key, at_premises, fields, premises):
    return key if key in (premises if at_premises else fields) else "<key>"


def _check_keys(node, path, fields, premises, issues):
    if isinstance(node, _ObjectPairs):
        seen = {}
        for index, (key, value) in enumerate(node):
            in_roster = path == "premises"
            label = _safe_key(key, in_roster, fields, premises)
            field = f"{path}.{label}" if path else label
            if key in seen:
                issues.add("duplicate_json_key", field, duplicate_positions=[seen[key], index],
                           duplicate_premise_ids=[key] if in_roster and key in premises else [])
            else:
                seen[key] = index
            _check_keys(value, field, fields, premises, issues)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _check_keys(child, f"{path}.{index}" if path else str(index), fields, premises, issues)


def parse_response(raw, schema, premises, *, allow_output_wrapper=False):
    """Use bounded diagnostic fields and reject duplicate keys before JSON decoding can discard them."""
    fields = {key for node in (schema, *schema.get("$defs", {}).values()) for key in node.get("properties", {})}
    issues = _Issues()
    try:
        pairs = json.loads(raw, object_pairs_hook=_ObjectPairs)
        wrapped = (allow_output_wrapper and isinstance(pairs, _ObjectPairs) and len(pairs) == 1
                   and pairs[0][0] == "output" and isinstance(pairs[0][1], _ObjectPairs))
        _check_keys(pairs[0][1] if wrapped else pairs, "", fields, premises, issues)
    except (ValueError, RecursionError, TypeError):
        raise CriticValidationError("malformed_provider_response", "<root>", subtype="invalid_json") from None
    issues.check("duplicate_key")
    try:
        if wrapped:
            return CriticOutput.model_validate(json.loads(raw)["output"])
        return CriticOutput.model_validate_json(raw)
    except ValidationError as error:
        issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
        kind = issue["type"]
        subtype = {"missing": "missing", "extra_forbidden": "extra", "literal_error": "enum",
                   "json_invalid": "invalid_json"}.get(kind, "type")
        if kind.endswith(("too_short", "too_long")):
            subtype = "bounds"
        parts = [str(part) if isinstance(part, int) else _safe_key(
            part, index == 1 and issue["loc"][0] == "premises", fields, premises
        ) for index, part in enumerate(issue["loc"])]
        rule = "malformed_provider_response" if subtype == "invalid_json" else "response_schema_rejected"
        raise CriticValidationError(rule, ".".join(parts) or "<root>", subtype=subtype) from None


def _duplicates(refs):
    return [index for index, ref in enumerate(refs) if ref in refs[:index]]


def prompt_alias_kinds(payload):
    """Identify context aliases actually shown on the wire, including untitled papers."""
    rows = [*payload["evidence"], *payload.get("qualifier_passages", {}).values()]
    return {**{item["paper_id"]: "paper_alias" for item in rows},
            **{alias: "shared_excerpt" for alias in payload.get("source_excerpts", {})}}


def _check_refs(issues, path, refs, trusted, context_aliases):
    unexpected = [(index, ref) for index, ref in enumerate(refs) if ref not in trusted]
    duplicate = _duplicates(refs)
    if unexpected or duplicate:
        aliases = []
        for position, ref in unexpected:
            if not re.fullmatch(DIAGNOSTIC_ALIAS_PATTERN, ref):
                continue
            kind = context_aliases.get(ref)
            if kind is None:
                upper = ref.upper()
                kind = "case_variant" if upper in trusted or upper in context_aliases else "unissued_alias"
            aliases.append({"position": position, "alias": ref, "kind": kind})
            if len(aliases) >= MAX_DIAGNOSTIC_ALIASES:
                break
        issues.add("invalid_evidence_reference", path, unexpected_reference_count=len(unexpected), unexpected_aliases=aliases,
                   unreported_reference_count=len(unexpected) - len(aliases), duplicate_positions=duplicate[:16])


def _check_sources(output, trusted, context_aliases, issues):
    cited = set()
    for index, issue in enumerate(output.issues):
        _check_refs(issues, f"issues.{index}.refs", issue.refs, trusted, context_aliases)
        cited.update(issue.refs)
    for key, premise in output.premises.items():
        _check_refs(issues, f"premises.{key}.refs", premise.refs, trusted, context_aliases)
        cited.update(premise.refs)
    if output.methodology is not None:
        _check_refs(issues, "methodology.refs", output.methodology.refs, trusted, context_aliases)
        cited.update(output.methodology.refs)
    declared = [source.reference for source in output.sources]
    _check_refs(issues, "sources", declared, trusted, context_aliases)
    if set(declared) != cited:
        issues.add("source_attribution", "sources", missing_aliases=sorted((cited & trusted) - set(declared)),
                   unexpected_reference_count=len(set(declared) - cited))
    issues.check()
    return {source.reference: source.role for source in output.sources}


def _check_premises(output, premises, issues):
    supplied = set(output.premises)
    if supplied != set(premises):
        issues.add("premise_coverage", "premises", missing_premise_ids=sorted(set(premises) - supplied),
                   unexpected_reference_count=len(supplied - set(premises)))
    elif not any(premise.material for premise in output.premises.values()):
        issues.add("premise_materiality", "premises")
    issues.check()


def _substantial(text):
    return bool(text) and sum(char.isalnum() for char in text) >= 12 and any(char.isalpha() for char in text)


def _check_issue(issue, index, output, primary, anchors, issues):
    path = f"issues.{index}"
    if issue.impact not in ISSUE_IMPACTS[issue.kind]:
        issues.add("issue_impact", f"{path}.impact")
    premise = output.premises.get(issue.premise)
    if issue.premise is not None and (premise is None or not premise.material):
        issues.add("objection_link", f"{path}.premise")
    if issue.impact in {"repairable", "unresolved"}:
        if not _substantial(issue.action) or issue.action.casefold() == issue.rationale.casefold():
            issues.add("abstention_blocker" if issue.kind == "blocker" else "revision_without_action", f"{path}.action")
    elif issue.action is not None:
        issues.add("issue_impact", f"{path}.action")

    if issue.kind == "counterevidence":
        if not premise or premise.status != "refuted" or not (primary & set(premise.refs) & set(issue.refs)):
            issues.add("primary_refutation", f"{path}.refs")
        if issue.scope != "same_scope":
            issues.add("objection_basis", f"{path}.scope")
    elif issue.kind == "prior_work":
        if not primary.intersection(issue.refs):
            issues.add("novelty_without_primary_evidence", f"{path}.refs")
        if issue.scope is None or (issue.impact == "decisive" and issue.scope != "same_scope"
                                   or issue.impact == "context" and issue.scope == "same_scope"):
            issues.add("novelty_scope", f"{path}.scope")
    elif issue.scope is not None:
        issues.add("objection_basis", f"{path}.scope")

    if issue.kind == "design":
        design = issue.design
        if (design is None or design.excerpt not in anchors.get(design.anchor, "") or not all(map(
                _substantial, (design.excerpt, design.requirement, issue.rationale)))
                or len({value.casefold() for value in (design.excerpt, design.requirement, issue.rationale)}) != 3):
            issues.add("design_mismatch", f"{path}.design")
    elif issue.design is not None:
        issues.add("design_mismatch", f"{path}.design")
    if issue.kind == "blocker" and ((premise is not None and premise.status != "unresolved")
                                    or not _substantial(issue.rationale)):
        issues.add("abstention_blocker", path)
    if issue.impact != "context" and not _substantial(issue.rationale):
        issues.add("objection_basis", f"{path}.rationale")


def _check_judgments(output, roles, anchors, issues):
    primary = {ref for ref, role in roles.items() if role in PRIMARY_ROLES}
    support = {ref for ref, role in roles.items() if role in SUPPORT_ROLES}
    refuted = {issue.premise for issue in output.issues if issue.kind == "counterevidence"}
    for key, premise in output.premises.items():
        path = f"premises.{key}.refs"
        if not _substantial(premise.rationale):
            issues.add("premise_materiality", f"premises.{key}.rationale")
        if premise.status == "supported" and (not premise.refs or (premise.material and not support.intersection(premise.refs))):
            issues.add("uncited_premise_verdict", path)
        if premise.status == "refuted" and not primary.intersection(premise.refs):
            issues.add("primary_refutation", path)
        if premise.status == "refuted" and premise.material and key not in refuted:
            issues.add("unlisted_refutation", path)
    prior = [issue for issue in output.issues if issue.kind == "prior_work"]
    if not _substantial(output.judgment.rationale):
        issues.add("verdict_policy", "judgment.rationale")
    if output.judgment.reviewed_no_direct_match and (prior or refuted):
        issues.add("judgment_conflict", "judgment.reviewed_no_direct_match")
    for index, issue in enumerate(output.issues):
        _check_issue(issue, index, output, primary, anchors, issues)
        if issue.kind == "prior_work" and any(other.scope != issue.scope and other.premise == issue.premise
                                             and set(other.refs).intersection(issue.refs) for other in prior):
            issues.add("judgment_conflict", f"issues.{index}.scope")
    if output.methodology and set(output.methodology.refs) - support:
        issues.add("feasibility_grounding", "methodology.refs")
    issues.check()


def _completed_search(coverage):
    return (coverage.status in {"complete", "empty"} and coverage.execution in {None, "completed"}
            and coverage.queries_planned > 0 and coverage.queries_completed == coverage.queries_planned
            and not coverage.limitations)


def _verdict(output, material, evidence, coverage, premise_sources, support, issues):
    decisive = [issue for issue in output.issues if issue.impact == "decisive"]
    revisions = [issue for issue in output.issues if issue.impact == "repairable"]
    blockers = [issue for issue in output.issues if issue.impact == "unresolved"]
    if blockers and output.judgment.sufficiency == "sufficient":
        issues.add("abstention_conflict", "judgment.sufficiency")
    if coverage.status not in {"complete", "empty", "incomplete"}:
        issues.add("verdict_policy", "judgment")
    issues.check()

    if decisive:
        return "rejected", decisive[0]
    if revisions:
        return "requires_revision", revisions[0]
    if blockers:
        return "insufficient_evidence", blockers[0]

    originals = {item.reference for item in evidence if item.origin == "original" and item.reference in support}
    same_prior = any(issue.kind == "prior_work" and issue.scope == "same_scope" for issue in output.issues)
    partial_prior = any(issue.kind == "prior_work" and issue.scope == "partially_overlapping" for issue in output.issues)
    links = {key: originals.intersection(premise.refs) for key, premise in material.items()}
    if (_completed_search(coverage) and coverage.status == "complete" and coverage.included_claims > 0
            and not same_prior and (partial_prior or output.judgment.reviewed_no_direct_match)
            and output.judgment.sufficiency == "sufficient" and output.judgment.significance == "meaningful_uncertainty"
            and all(premise.status == "supported" for premise in material.values()) and any(links.values())
            and all(not premise_sources.get(key) or refs.intersection(premise_sources[key]) for key, refs in links.items())):
        return "supported", None
    rule = "unsupported_positive_verdict" if output.judgment.sufficiency == "sufficient" else "verdict_policy"
    issues.add(rule, "judgment")
    issues.check()


def _unique(refs):
    return list(dict.fromkeys(refs))


def _statement(rationale, refs):
    return {"basis": "evidence" if refs else "logical_reasoning", "rationale": rationale, "evidence_refs": refs}


def _novelty(output, coverage):
    prior = [issue for issue in output.issues if issue.kind == "prior_work"]
    if prior:
        witness = next((issue for issue in prior if issue.scope == "same_scope"), prior[0])
        status = "already_addressed" if witness.scope == "same_scope" else "partially_investigated"
        return {"status": status, **_statement(witness.rationale, witness.refs)}
    if output.judgment.reviewed_no_direct_match and _completed_search(coverage):
        return {"status": "no_relevant_counterevidence", **_statement(
            "No directly relevant prior investigation was identified in the searched indexed corpus.", [])}
    return {"status": "insufficient_information", **_statement(
        "The supplied search and assessments do not establish whether prior work addressed the question.", [])}


def resolve(output, evidence, premises, coverage, *, premise_sources, qualifier_refs, publication_groups,
            design_sources, prompt_aliases=None):
    """Validate exact aliases, scope and coherence before constructing a scientific result."""
    issues = _Issues()
    _check_premises(output, premises, issues)
    trusted = {item.reference for item in evidence if item.kind == "trusted_claim"}
    context_aliases = {**(prompt_aliases or {}), **{key: "premise_id" for key in premises},
                       **{item.reference: "qualifier_passage" for item in evidence if item.kind == "source_context"}}
    roles = _check_sources(output, trusted, context_aliases, issues)
    _check_judgments(output, roles, design_sources, issues)
    material = {key: premise for key, premise in output.premises.items() if premise.material}
    support = {ref for ref, role in roles.items() if role in SUPPORT_ROLES}
    verdict, driver = _verdict(output, material, evidence, coverage, premise_sources, support, issues)
    supporting = _unique(ref for premise in material.values() if premise.status == "supported" for ref in premise.refs)
    counter = _unique(ref for issue in output.issues if issue.kind in {"counterevidence", "prior_work"} for ref in issue.refs)
    summary = _statement(output.judgment.rationale, [])
    result = CriticResult(
        verdict=verdict, verdict_reason=_statement(driver.rationale, driver.refs) if driver else summary,
        evidence_sufficiency={"status": output.judgment.sufficiency, **summary},
        novelty=_novelty(output, coverage), scientific_significance={"status": output.judgment.significance, **summary},
        premises=[PremiseAssessment(premise_id=key, premise=text, material=output.premises[key].material,
                                    status=output.premises[key].status, rationale=output.premises[key].rationale,
                                    evidence_refs=output.premises[key].refs) for key, text in premises.items()],
        evidence_attribution=output.sources,
        alternative_explanations=[_statement(issue.rationale, issue.refs) for issue in output.issues if issue.kind == "alternative"],
        feasibility_objections=[_statement(output.methodology.rationale, output.methodology.refs)] if output.methodology else [],
        material_objections=[{"kind": OBJECTION_KINDS[issue.kind], **_statement(issue.rationale, issue.refs)}
                             for issue in output.issues if issue.impact != "context"],
        unresolved_concerns=[_statement(issue.rationale, issue.refs) for issue in output.issues if issue.kind == "blocker"],
        recommended_revisions=[issue.action for issue in output.issues if issue.impact == "repairable"],
        supporting_evidence_refs=supporting, counterevidence_refs=counter,
    )
    return result, CriticV4Details(premise_source_refs=premise_sources, qualifier_refs=qualifier_refs,
                                   publication_groups=publication_groups, issues=output.issues,
                                   judgment=output.judgment, methodology=output.methodology)
