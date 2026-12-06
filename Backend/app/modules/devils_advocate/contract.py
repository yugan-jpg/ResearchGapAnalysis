"""Validate critic output against the exact evidence and premises sent to the provider."""

import json

from app.modules.research_gap_analysis.llm import ScientificValidationError
from app.schemas.devils_advocate import (
    MAX_CRITIC_VIOLATIONS, CriticContractDetails, CriticOutput, CriticResult, CriticViolation, PremiseAssessment,
)

PRIOR_SCOPES = {"already_addressed": "same_scope", "partially_investigated": "partially_overlapping"}
POSITIVE_NOVELTY = {"partially_investigated", "no_relevant_counterevidence"}
STATEMENT_FIELDS = ("verdict_reason", "evidence_sufficiency", "scientific_significance")
STATEMENT_LISTS = ("alternative_explanations", "material_objections", "unresolved_concerns")


def novelty_choices(retrieval):
    choices = ["insufficient_information", *PRIOR_SCOPES]
    if retrieval.status in {"complete", "empty"}:
        choices.append("no_relevant_counterevidence")
    return choices


def permits_supported(retrieval):
    return retrieval.status == "complete" and retrieval.included_claims > 0


class CriticValidationError(ScientificValidationError):
    def __init__(self, issues, *, structural):
        first = issues.entries[0]
        super().__init__(first.rule, "Return a response satisfying the critic contract.", field_path=first.field)
        self.entries = issues.entries
        self.count = issues.count
        self.structural = structural


class _Issues:
    def __init__(self):
        self.entries = []
        self.count = 0

    def add(self, rule, field, **details):
        self.count += 1
        if len(self.entries) < MAX_CRITIC_VIOLATIONS:
            self.entries.append(CriticViolation(rule=rule, field=field, **details))

    def raise_if_any(self, *, structural=False):
        if self.count:
            raise CriticValidationError(self, structural=structural)


class _ObjectPairs(list):
    """Keep object field order and duplicates separate from JSON arrays."""


def _check_keys(node, path, schema_fields, aliases, premises, issues):
    if isinstance(node, _ObjectPairs):
        seen = {}
        for index, (key, value) in enumerate(node):
            known = aliases if path == "evidence_attribution" else premises if path == "premises" else schema_fields
            label = key if key in known else "<key>"
            field = f"{path}.{label}" if path else label
            if key in seen:
                duplicate_premises = [key] if path == "premises" and key in premises else []
                issues.add("duplicate_json_key", field, duplicate_positions=[seen[key], index],
                           duplicate_premise_ids=duplicate_premises)
            else:
                seen[key] = index
            _check_keys(value, field, schema_fields, aliases, premises, issues)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _check_keys(child, f"{path}[{index}]", schema_fields, aliases, premises, issues)


def parse_response(raw, schema, aliases, premises):
    """Reject duplicate JSON keys before Pydantic can discard any occurrence."""
    try:
        pairs = json.loads(raw, object_pairs_hook=_ObjectPairs)
        fields = {key for node in (schema, *schema.get("$defs", {}).values()) for key in node.get("properties", {})}
        issues = _Issues()
        _check_keys(pairs, "", fields, aliases, premises, issues)
    except (ValueError, RecursionError):
        # Preserve the structured handler's existing sanitized JSON/schema error classification.
        return CriticOutput.model_validate_json(raw)
    issues.raise_if_any(structural=True)
    return CriticOutput.model_validate_json(raw)


def _duplicate_positions(refs):
    seen = set()
    duplicates = []
    for index, ref in enumerate(refs):
        if ref in seen:
            duplicates.append(index)
        seen.add(ref)
    return duplicates


def _check_refs(issues, path, refs, trusted, *, rule="invalid_evidence_reference"):
    unexpected = sum(ref not in trusted for ref in refs)
    duplicates = _duplicate_positions(refs)
    if unexpected or duplicates:
        issues.add(rule, path, unexpected_reference_count=unexpected, duplicate_positions=duplicates)
        return False
    return True


def _check_rosters(result, issues, trusted, premises):
    role_keys = set(result.evidence_attribution)
    if role_keys != trusted:
        issues.add("source_attribution", "evidence_attribution", missing_aliases=sorted(trusted - role_keys),
                   unexpected_reference_count=len(role_keys - trusted))
    expected = set(premises)
    actual = set(result.premises)
    if actual != expected:
        issues.add("premise_coverage", "premises", missing_premise_ids=sorted(expected - actual),
                   unexpected_reference_count=len(actual - expected))
    if len(result.premises) + len(result.additional_premises) > 32:
        issues.add("premise_coverage", "additional_premises")
    if actual == expected and not any(result.premises[key].material for key in premises):
        issues.add("premise_coverage", "premises", expected=["material_supplied_premise"])


def _check_novelty(result, coverage, trusted, counter_valid, issues):
    item = result.novelty
    allowed = novelty_choices(coverage)
    if item.status not in allowed:
        issues.add("incomplete_novelty_search", "novelty.status", expected=allowed, actual=item.status)
    refs_valid = _check_refs(issues, "novelty.evidence_refs", item.evidence_refs, trusted, rule="invalid_novelty_citations")
    if bool(item.evidence_refs) != (item.basis == "evidence") or (
        item.status == "no_relevant_counterevidence" and item.evidence_refs
    ):
        issues.add("invalid_novelty_citations", "novelty.evidence_refs")
        refs_valid = False
    scope = PRIOR_SCOPES.get(item.status)
    if item.scope != scope:
        issues.add("novelty_scope", "novelty.scope", expected=[scope or "null"], actual=item.scope or "null")
    if not scope or not refs_valid or not counter_valid or any(ref not in result.evidence_attribution for ref in item.evidence_refs):
        return None
    witnesses = {ref for ref in item.evidence_refs if result.evidence_attribution[ref].startswith("primary_")
                 and ref in result.counterevidence_refs}
    if not witnesses:
        issues.add("novelty_without_primary_evidence", "novelty.evidence_refs")
    return witnesses if item.scope == scope else None


def _check_premises(result, premises, trusted, counter_valid, issues):
    judgments = {key: result.premises[key] for key in premises if key in result.premises}
    paths = {key: f"premises.{key}" for key in judgments}
    for index, item in enumerate(result.additional_premises):
        key = f"A{index + 1}"
        judgments[key] = item
        paths[key] = f"additional_premises[{index}]"
    refs_valid = {}
    for key, item in judgments.items():
        path = paths[key]
        if item.material == bool(item.immaterial_reason):
            issues.add("premise_coverage", f"{path}.immaterial_reason")
        valid = _check_refs(issues, f"{path}.evidence_refs", item.evidence_refs, trusted)
        refs_valid[key] = valid
        if item.status != "unresolved" and not item.evidence_refs:
            issues.add("uncited_premise_verdict", f"{path}.evidence_refs")
            refs_valid[key] = False
        if valid and counter_valid and item.status == "refuted" and item.evidence_refs and not (
            set(item.evidence_refs).intersection(result.counterevidence_refs)
        ):
            issues.add("unlisted_refutation", f"{path}.evidence_refs")
    return judgments, refs_valid


def _check_statement(issues, path, item, trusted):
    valid = _check_refs(issues, f"{path}.evidence_refs", item.evidence_refs, trusted)
    if bool(item.evidence_refs) != (item.basis == "evidence"):
        issues.add("objection_basis", f"{path}.basis")
        valid = False
    return valid


def _check_objections(result, judgments, premise_refs_valid, witnesses, counter_valid, objection_refs_valid,
                      missing_premises, design_sources, issues):
    decisive = False
    complete = True
    for index, item in enumerate(result.material_objections):
        path = f"material_objections[{index}]"
        if item.premise_id in missing_premises:
            complete = False
            continue
        target = judgments.get(item.premise_id)
        if item.premise_id is not None and (target is None or not target.material):
            issues.add("objection_link", f"{path}.premise_id")
            complete = False
            continue
        if item.kind == "contrary_evidence" and (target is None or target.status != "refuted"):
            issues.add("objection_link", f"{path}.premise_id", expected=["refuted_material_premise"])
            complete = False
        elif item.kind == "scientific_scope_or_design" and not _specific_design(item.design_mismatch, design_sources):
            issues.add("design_mismatch", f"{path}.design_mismatch")
            complete = False
        elif item.kind != "scientific_scope_or_design" and item.design_mismatch is not None:
            issues.add("design_mismatch", f"{path}.design_mismatch", expected=["null"])
            complete = False
        elif not objection_refs_valid[index]:
            complete = False
        elif item.kind == "scientific_scope_or_design":
            decisive = True
        elif item.kind == "already_addressed":
            if result.novelty.status != "already_addressed":
                issues.add("objection_link", f"{path}.kind", expected=["already_addressed_novelty"], actual=result.novelty.status)
                complete = False
            elif witnesses:
                if witnesses.intersection(item.evidence_refs):
                    decisive = True
                else:
                    issues.add("objection_link", f"{path}.evidence_refs", missing_aliases=sorted(witnesses))
                    complete = False
            else:
                complete = False
        elif item.kind == "contrary_evidence":
            if not counter_valid or not premise_refs_valid[item.premise_id]:
                complete = False
            elif set(target.evidence_refs).intersection(item.evidence_refs, result.counterevidence_refs):
                decisive = True
            else:
                issues.add("objection_link", f"{path}.evidence_refs")
                complete = False
    return decisive, complete


def _specific_design(mismatch, design_sources):
    # Separate the requirements structurally. Entailment and specificity still need review.
    if mismatch is None or mismatch.design_feature not in design_sources.get(mismatch.anchor, ""):
        return False
    parts = (mismatch.question_requirement, mismatch.design_feature, mismatch.consequence)
    return len({" ".join(value.casefold().split()) for value in parts}) == 3


def _check_revisions_and_abstention(result, judgments, decisive, witnesses, missing_premises, issues):
    if result.verdict == "requires_revision" and (not result.material_objections or not result.recommended_revisions):
        field = "material_objections" if not result.material_objections else "recommended_revisions"
        issues.add("revision_without_action", field)
    for index, revision in enumerate(result.recommended_revisions):
        path = f"recommended_revisions[{index}]"
        if (revision.objection_index is None) == (revision.premise_id is None):
            issues.add("revision_without_action", path, expected=["one_objection_or_premise_link"])
        elif revision.objection_index is not None and not 0 <= revision.objection_index < len(result.material_objections):
            issues.add("revision_without_action", f"{path}.objection_index")
        elif revision.premise_id is not None and revision.premise_id not in missing_premises and (
            revision.premise_id not in judgments or not judgments[revision.premise_id].material
        ):
            issues.add("revision_without_action", f"{path}.premise_id")
        if revision.action.casefold() == revision.intended_effect.casefold():
            issues.add("revision_without_action", f"{path}.intended_effect")
    if result.verdict == "insufficient_evidence":
        if result.abstention is None:
            issues.add("abstention_blocker", "abstention")
        elif result.abstention.premise_id is not None and result.abstention.premise_id not in missing_premises:
            target = judgments.get(result.abstention.premise_id)
            if target is None or not target.material or target.status != "unresolved":
                issues.add("abstention_blocker", "abstention.premise_id", expected=["unresolved_material_premise"])
        if result.evidence_sufficiency.status == "sufficient" or decisive or (
            result.novelty.status == "already_addressed" and witnesses
        ):
            issues.add("abstention_conflict", "verdict")
    elif result.abstention is not None:
        issues.add("abstention_blocker", "abstention", expected=["null"])


def _check_feasibility(result, trusted, status, issues):
    for index, item in enumerate(result.feasibility_objections):
        path = f"feasibility_objections[{index}]"
        _check_refs(issues, f"{path}.evidence_refs", item.evidence_refs, trusted)
        if item.grounding == "preliminary_assessment" and status != "included":
            issues.add("feasibility_grounding", f"{path}.grounding", expected=["included"], actual=status)
        if item.dimension != "methodology":
            if item.grounding == "trusted_methodology":
                issues.add("feasibility_grounding", f"{path}.grounding", expected=["unverified", "preliminary_assessment"],
                           actual=item.grounding)
            if item.rationale is not None:
                issues.add("feasibility_grounding", f"{path}.rationale", expected=["null"])
            if item.evidence_refs:
                issues.add("feasibility_grounding", f"{path}.evidence_refs", expected=["empty"])
        else:
            if item.rationale is None:
                issues.add("feasibility_grounding", f"{path}.rationale")
            if bool(item.evidence_refs) != (item.grounding == "trusted_methodology"):
                issues.add("feasibility_grounding", f"{path}.evidence_refs")


def _check_supported(result, evidence, premises, premise_sources, judgments, valid_refs, support_valid, retrieval, issues):
    if not permits_supported(retrieval) or result.novelty.status not in POSITIVE_NOVELTY or (
        result.evidence_sufficiency.status != "sufficient" or result.evidence_sufficiency.basis != "evidence"
    ) or result.scientific_significance.status != "meaningful_uncertainty" or (
        any(item.material and item.status != "supported" for item in judgments.values())
    ) or result.material_objections or result.unresolved_concerns:
        issues.add("unsupported_positive_verdict", "verdict")
    if not support_valid or set(premises) != set(result.premises):
        return
    original = {item.reference for item in evidence if item.kind == "trusted_claim" and item.origin == "original"}
    linked_original = False
    complete = True
    for key in premises:
        item = judgments[key]
        if not item.material or item.status != "supported":
            continue
        if not valid_refs[key]:
            complete = False
            continue
        linked = set(item.evidence_refs).intersection(result.supporting_evidence_refs)
        bound_sources = original.intersection(premise_sources.get(key, ()))
        if not linked or (bound_sources and not bound_sources.intersection(linked)):
            issues.add("unsupported_positive_verdict", f"premises.{key}.evidence_refs")
        linked_original |= bool(original.intersection(linked))
    if complete and not linked_original:
        issues.add("unsupported_positive_verdict", "supporting_evidence_refs")


def validate_result(result, evidence, premises, retrieval, *, premise_sources=None, feasibility_status="unavailable",
                    design_sources=None):
    issues = _Issues()
    trusted = {item.reference for item in evidence if item.kind == "trusted_claim"}
    _check_rosters(result, issues, trusted, premises)
    counter_valid = _check_refs(issues, "counterevidence_refs", result.counterevidence_refs, trusted)
    support_valid = _check_refs(issues, "supporting_evidence_refs", result.supporting_evidence_refs, trusted)
    witnesses = _check_novelty(result, retrieval, trusted, counter_valid, issues)
    judgments, valid_refs = _check_premises(result, premises, trusted, counter_valid, issues)
    missing_premises = set(premises) - set(result.premises)
    for field in STATEMENT_FIELDS:
        _check_statement(issues, field, getattr(result, field), trusted)
    checked = {field: [_check_statement(issues, f"{field}[{index}]", item, trusted)
                       for index, item in enumerate(getattr(result, field))] for field in STATEMENT_LISTS}
    decisive, complete = _check_objections(result, judgments, valid_refs, witnesses, counter_valid,
                                          checked["material_objections"], missing_premises, design_sources or {}, issues)
    _check_revisions_and_abstention(result, judgments, decisive, witnesses, missing_premises, issues)
    _check_feasibility(result, trusted, feasibility_status, issues)
    if result.verdict == "supported":
        _check_supported(result, evidence, premises, premise_sources or {}, judgments, valid_refs, support_valid, retrieval, issues)
    if result.verdict == "rejected" and complete and not decisive:
        issues.add("rejection_without_objection", "material_objections")
    issues.raise_if_any()


_OPERATIONAL_CHECKS = {"data_access": "data access", "resources": "resource availability", "ethics": "ethical approval",
                       "permissions": "study permissions"}


def materialize(result, premises, premise_sources, qualifier_refs):
    """Reconstruct canonical text and retain v3 links alongside the stable API result."""
    public = result.model_dump(exclude={"premises", "additional_premises", "evidence_attribution", "abstention"})
    public["premises"] = [PremiseAssessment(premise_id=key, premise=text, **result.premises[key].model_dump(
        exclude={"immaterial_reason"})) for key, text in premises.items()]
    public["premises"].extend(PremiseAssessment(premise_id=None, **item.model_dump(exclude={"immaterial_reason"}))
                              for item in result.additional_premises)
    public["evidence_attribution"] = [{"reference": key, "role": role} for key, role in result.evidence_attribution.items()]
    public["novelty"].pop("scope")
    public["material_objections"] = [item.model_dump(exclude={"premise_id", "design_mismatch"}) for item in result.material_objections]
    public["recommended_revisions"] = [item.action for item in result.recommended_revisions]
    public["feasibility_objections"] = [
        {"basis": "evidence" if item.evidence_refs else "logical_reasoning", "evidence_refs": item.evidence_refs,
         "rationale": item.rationale if item.dimension == "methodology" else
         f"Confirm {_OPERATIONAL_CHECKS[item.dimension]} for the proposed study ({item.grounding.replace('_', ' ')})."}
        for item in result.feasibility_objections
    ]
    extra_ids = [f"A{index + 1}" for index in range(len(result.additional_premises))]
    reasons = {key: item.immaterial_reason for key, item in (*result.premises.items(), *zip(extra_ids, result.additional_premises))
               if item.immaterial_reason is not None}
    details = CriticContractDetails(premise_source_refs=premise_sources, qualifier_refs=qualifier_refs,
                                    immaterial_reasons=reasons, additional_premise_ids=extra_ids,
                                    novelty_scope=result.novelty.scope, material_objections=result.material_objections,
                                    recommended_revisions=result.recommended_revisions,
                                    feasibility_objections=result.feasibility_objections, abstention=result.abstention)
    return CriticResult.model_validate(public), details
