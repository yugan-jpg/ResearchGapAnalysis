"""Synthetic contract cases with explicit expected scientific reasoning for review."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.modules.devils_advocate import contract, evaluator
from app.modules.devils_advocate.context import bounded_payload
from app.schemas.devils_advocate import CriticOutput, EvidenceItem, MAX_CRITIC_VIOLATIONS, RetrievalCoverage
from app.schemas.research_gaps import GapCategory
from test_devils_advocate import assess_statement, objection, response_for


def coverage(status, included=1):
    return RetrievalCoverage(status=status, execution="completed", searched_at=datetime.now(timezone.utc),
                             queries_planned=4, queries_completed=4, queries_at_limit=0, eligible_chunks=included,
                             contextual_only_chunks=0, excluded_chunks=0, included_claims=included, limitations=[])


def source(ref, paper, quote, *, chunk="bench", kind="trusted_claim", origin="original", **fields):
    trust = {"claim_id": f"claim-{ref}", "source_fingerprint": f"digest-{ref}", "category": "finding", "claim_text": quote}
    return EvidenceItem(reference=ref, paper_id=paper, chunk_id=chunk, page_number=2, quote=quote, kind=kind, origin=origin,
                        **(trust if kind == "trusted_claim" else {}), **fields)


@pytest.fixture
def example():
    spring = source("L1", "paper-a", "Our randomized bench tests measured calibration drift only in spring conditions.")
    review = source("L2", "paper-b", "This review summarizes previous calibration experiments.")
    winter = source("R1", "paper-c", "Our field study measured winter calibration drift under protocol Q.", origin="retrieved")
    qualifier = source("S1", "paper-a", "Bench tests used stable supply and one instrument type.", kind="source_context")
    premises = {"P1": "Prior protocol Q tests covered only spring conditions."}
    return [spring, review, winter, qualifier], premises


def valid(example, verdict="supported"):
    evidence, premises = example
    payload = {"evidence": [item.model_dump() for item in evidence], "original_premises": premises}
    result = response_for(payload, verdict)
    result["evidence_attribution"].update(L2="review_summary", R1="primary_observational")
    if verdict == "supported":
        result["novelty"] = assess_statement("The winter field study partly overlaps, with a different setting from the proposed bench study.",
                                             "R1", status="partially_investigated", scope="partially_overlapping")
        result["counterevidence_refs"] = ["R1"]
    return result


def validate(example, data, status="complete", **kwargs):
    evidence, premises = example
    return contract.validate_result(CriticOutput.model_validate(data), evidence, premises,
                                    coverage(status, int(any(item.origin == "retrieved" for item in evidence))), **kwargs)


@pytest.mark.parametrize("case,rule,path", [
    ("missing_role", "source_attribution", "evidence_attribution"),
    ("extra_role", "source_attribution", "evidence_attribution"),
    ("unknown_role_alias", "source_attribution", "evidence_attribution"),
    ("omitted_role_alias", "source_attribution", "evidence_attribution"),
    ("missing_premise", "premise_coverage", "premises"),
    ("added_material_only", "premise_coverage", "premises"),
    ("immaterial_without_reason", "premise_coverage", "premises.P1.immaterial_reason"),
    ("incomplete_novelty", "incomplete_novelty_search", "novelty.status"),
    ("cited_absence", "invalid_novelty_citations", "novelty.evidence_refs"),
    ("context_citation", "invalid_evidence_reference", "verdict_reason.evidence_refs"),
    ("omitted_citation", "invalid_evidence_reference", "supporting_evidence_refs"),
    ("duplicate_citation", "invalid_evidence_reference", "supporting_evidence_refs"),
    ("logical_citation", "objection_basis", "verdict_reason.basis"),
    ("uncited_premise", "uncited_premise_verdict", "premises.P1.evidence_refs"),
    ("unlisted_refutation", "unlisted_refutation", "premises.P1.evidence_refs"),
    ("review_witness", "novelty_without_primary_evidence", "novelty.evidence_refs"),
    ("unrelated_original_support", "unsupported_positive_verdict", "supporting_evidence_refs"),
    ("unlinked_revision", "revision_without_action", "recommended_revisions[0]"),
    ("generic_revision", "revision_without_action", "recommended_revisions[0].intended_effect"),
    ("rejection_on_absence", "rejection_without_objection", "material_objections"),
    ("secondary_objection", "objection_link", "material_objections[0].evidence_refs"),
    ("contrary_other_premise", "objection_link", "material_objections[0].premise_id"),
    ("contrary_unrelated_counterevidence", "objection_link", "material_objections[0].evidence_refs"),
    ("generic_design", "design_mismatch", "material_objections[0].design_mismatch"),
    ("unanchored_design", "design_mismatch", "material_objections[0].design_mismatch"),
    ("unexplained_abstention", "abstention_blocker", "abstention"),
    ("decisive_abstention", "abstention_conflict", "verdict"),
    ("unsupported_access", "feasibility_grounding", "feasibility_objections[0].rationale"),
    ("unsupplied_feasibility", "feasibility_grounding", "feasibility_objections[0].grounding"),
    ("incorrect_novelty_scope", "novelty_scope", "novelty.scope"),
])
def test_scientific_rule_matrix(example, case, rule, path):
    data = valid(example)
    status = "complete"
    if case == "missing_role":
        del data["evidence_attribution"]["R1"]
    elif case in {"extra_role", "unknown_role_alias", "omitted_role_alias"}:
        alias = {"extra_role": "S1", "unknown_role_alias": "paper-a", "omitted_role_alias": "R2"}[case]
        data["evidence_attribution"][alias] = "unclear"
    elif case == "missing_premise":
        del data["premises"]["P1"]
    elif case in {"added_material_only", "immaterial_without_reason"}:
        data["premises"]["P1"].update(material=False)
        if case == "added_material_only":
            data["premises"]["P1"]["immaterial_reason"] = "An incidental operating constraint."
            data["additional_premises"] = [{"premise": "Instruments were powered.", "material": True, "status": "supported",
                                             "rationale": "The instruments produced observations.", "evidence_refs": ["L1"],
                                             "immaterial_reason": None}]
    elif case in {"incomplete_novelty", "cited_absence"}:
        status = "incomplete" if case == "incomplete_novelty" else "complete"
        refs = ["R1"] if case == "cited_absence" else []
        data["novelty"] = assess_statement("No directly relevant work in these passages.", *refs,
                                           status="no_relevant_counterevidence", scope=None)
    elif case == "context_citation":
        data["verdict_reason"]["evidence_refs"] = ["S1"]
    elif case in {"omitted_citation", "duplicate_citation"}:
        data["supporting_evidence_refs"] = ["L1", "R2" if case == "omitted_citation" else "L1"]
    elif case == "logical_citation":
        data["verdict_reason"]["basis"] = "logical_reasoning"
    elif case == "uncited_premise":
        data["premises"]["P1"]["evidence_refs"] = []
    elif case == "unlisted_refutation":
        data["premises"]["P1"].update(status="refuted", evidence_refs=["L1"])
    elif case == "review_witness":
        data["novelty"]["evidence_refs"] = data["counterevidence_refs"] = ["L2"]
    elif case == "unrelated_original_support":
        data["premises"]["P1"]["evidence_refs"] = ["R1"]
        data["supporting_evidence_refs"] = ["L1", "R1"]
    elif case in {"unlinked_revision", "generic_revision"}:
        data = valid(example, "requires_revision")
        revision = data["recommended_revisions"][0]
        if case == "generic_revision":
            revision.update(action="Do more research.", intended_effect="Do more research.")
        else:
            revision["objection_index"] = None
    elif case in {"rejection_on_absence", "secondary_objection", "contrary_other_premise", "contrary_unrelated_counterevidence",
                   "generic_design", "unanchored_design", "decisive_abstention"}:
        data = valid(example, "rejected")
        item = data["material_objections"][0]
        if case == "rejection_on_absence":
            data["material_objections"] = [objection("We have no matching measurements.", kind="missing_evidence")]
        elif case == "secondary_objection":
            data["novelty"]["evidence_refs"].append("L2")
            item["evidence_refs"] = ["L2"]
        elif case.startswith("contrary_"):
            data["counterevidence_refs"].append("L2")
            item.update(kind="contrary_evidence", premise_id="P99" if case == "contrary_other_premise" else "P1",
                        evidence_refs=["L2"])
        elif case in {"generic_design", "unanchored_design"}:
            mismatch = None if case == "generic_design" else {"anchor": "research_question", "question_requirement": "Winter conditions",
                "design_feature": "An invented feature.", "consequence": "The observed season differs."}
            data["material_objections"] = [objection("The design could be unsuitable.", kind="scientific_scope_or_design", design_mismatch=mismatch)]
        else:
            data.update(verdict="insufficient_evidence", abstention=valid(example, "insufficient_evidence")["abstention"])
    elif case == "unexplained_abstention":
        data = valid(example, "insufficient_evidence")
        data["abstention"] = None
    elif case == "unsupported_access":
        data["feasibility_objections"][0]["rationale"] = "The investigator has approval to access the site."
    elif case == "unsupplied_feasibility":
        data["feasibility_objections"][0]["grounding"] = "preliminary_assessment"
    elif case == "incorrect_novelty_scope":
        data["novelty"]["scope"] = "same_scope"
    with pytest.raises(contract.CriticValidationError) as error:
        validate(example, data, status, design_sources={"research_question": "Does protocol Q remain reliable in winter?"})
    assert any(item.rule == rule and item.field == path for item in error.value.entries)


@pytest.mark.parametrize("status", ["complete", "empty", "incomplete"])
@pytest.mark.parametrize("verdict", ["supported", "requires_revision", "rejected", "insufficient_evidence"])
def test_reachable_verdict_matrix(example, status, verdict):
    if status == "empty":
        # Investigation can already be documented by an original, not a newly retrieved, paper.
        evidence, premises = example
        example = ([item.model_copy(update={"origin": "original"}) for item in evidence], premises)
        data = valid(example, "insufficient_evidence")
        if verdict == "rejected":
            data.update(verdict=verdict, abstention=None, novelty=assess_statement(
                "The original observational study measured the same outcome in winter under protocol Q.",
                "R1", status="already_addressed", scope="same_scope"), counterevidence_refs=["R1"],
                material_objections=[objection("Direct same-scope winter investigation.", "R1", kind="already_addressed")])
        elif verdict != "insufficient_evidence":
            data = valid(example, verdict)
    else:
        data = valid(example, verdict)
    if verdict == "supported" and status != "complete":
        with pytest.raises(contract.CriticValidationError, match="unsupported_positive_verdict"):
            validate(example, data, status)
    else:
        validate(example, data, status)


def test_logical_design_and_contrary_rejections_need_concrete_links(example):
    data = valid(example, "rejected")
    data["novelty"] = valid(example, "insufficient_evidence")["novelty"]
    data["material_objections"] = [objection("The proposed observation excludes the study season.",
        kind="scientific_scope_or_design", design_mismatch={"anchor": "proposed_observation",
        "design_feature": "spring-only bench tests", "question_requirement": "Measure winter drift",
        "consequence": "The tests cannot characterize the winter behavior of the instruments."})]
    validate(example, data, "incomplete", design_sources={"proposed_observation": "Run spring-only bench tests."})
    data["material_objections"] = [objection("The paper reports winter measurements that defeat this premise.", "R1",
                                              kind="contrary_evidence", premise_id="P1")]
    validate(example, data, "incomplete")


@pytest.mark.parametrize("role,quote", [
    ("primary_experimental", "We randomized instruments to humidity chambers and measured the resulting drift."),
    ("primary_observational", "We monitored sensors in winter without assigning their operating conditions."),
    ("primary_qualitative", "Our interviews with technicians identified how they recognize calibration errors."),
    ("primary_theoretical", "We derive a drift bound under stationary temperature and independent sensor errors."),
    ("primary_methodological", "We developed and benchmarked a new reference calibration procedure."),
    ("study_methods", "We applied the published calibration procedure to all bench instruments."),
    ("study_limitation", "Our study excluded winter conditions."),
    ("background_literature", "Published studies previously documented seasonal measurement drift."),
    ("review_summary", "Our review synthesized findings reported by earlier studies."),
    ("unclear", "Calibration error increased during winter."),
])
def test_source_role_examples_with_missing_optional_title(example, role, quote):
    evidence, premises = example
    updated = [item if item.reference != "R1" else item.model_copy(update={"quote": quote, "claim_text": quote})
               for item in evidence]
    data = valid(example, "insufficient_evidence")
    data["evidence_attribution"]["R1"] = role
    validate((updated, premises), data, "incomplete")


def test_shared_context_identical_quotes_and_long_canonical_premises():
    text = "La dérive de mesure dépend des conditions déclarées. " * 30
    original = source("L1", "paper-a", text, surrounding_text=f"[quoted span] Scope A.")
    other = source("L2", "paper-b", text, surrounding_text="[quoted span] Scope B.")
    context = source("S1", "paper-a", text + "Scope A.", kind="source_context")
    premises = {"P1": text}
    gap = SimpleNamespace(provenance_mode="genuine", discovery_pathway="limitation", research_question="Does the scope extend to winter?",
                          unresolved_question="Winter scope", primary_category=GapCategory.empirical, scope_limitations=[],
                          limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=[original, other, context], premises=premises, premise_sources={"P1": ["L1", "L2"]},
                               qualifier_refs={"L1": ["S1"]}, feasibility=None)
    omitted = source("R9", "paper-new", "å" * 3000, origin="retrieved")
    payload, packed, packed_coverage, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=12000), [omitted], coverage("complete"))
    assert len(text) > 1200
    assert payload["original_premises"]["P1"] == {"text": text, "source_refs": ["L1", "L2"]}
    shown = {item["reference"]: item for item in payload["evidence"]}
    assert set(shown) == {"L1", "L2", "S1"} and packed_coverage.status == "incomplete"
    assert shown["L1"]["qualifier_refs"] == ["S1"] and "surrounding_text" not in shown["L1"]
    assert "qualifier_refs" not in shown["L2"] and shown["L2"]["paper_id"] == "paper-b"
    assert shown["L2"]["surrounding_text"] == "[quoted span] Scope B."
    data = response_for(payload, "insufficient_evidence")
    parsed = CriticOutput.model_validate(data)
    contract.validate_result(parsed, packed, premises, packed_coverage)
    result, details = contract.materialize(parsed, premises, prepared.premise_sources, prepared.qualifier_refs)
    assert result.premises[0].premise == text and details.qualifier_refs == {"L1": ["S1"]}
    data["premises"]["P1"]["premise"] = "A different premise."
    with pytest.raises(ValidationError, match="Extra inputs"):
        CriticOutput.model_validate(data)


def test_duplicate_keys_are_detected_with_safe_diagnostics(example):
    evidence, premises = example
    aliases = {item.reference for item in evidence if item.kind == "trusted_claim"}
    fmt = evaluator.request_contract(coverage("complete"), aliases, premises, premises)[1]
    schema = fmt["json_schema"]["schema"]
    assert set(schema["properties"]["evidence_attribution"]["required"]) == aliases
    assert schema["properties"]["evidence_attribution"]["additionalProperties"] is False
    assert schema["properties"]["premises"]["required"] == ["P1"]
    raw = '{"evidence_attribution":{"L1":"primary_theoretical","L1":"unclear","sensitive":"unclear","sensitive":"unclear"},"premises":{"P1":{},"P1":{}}}'
    with pytest.raises(contract.CriticValidationError) as error:
        contract.parse_response(raw, schema, aliases, premises)
    assert error.value.structural and error.value.count == 3
    assert error.value.entries[0].field == "evidence_attribution.L1"
    assert error.value.entries[0].duplicate_positions == [0, 1]
    assert error.value.entries[1].field == "evidence_attribution.<key>"
    assert error.value.entries[2].duplicate_premise_ids == ["P1"]
    assert "sensitive" not in repr(error.value.entries)


def test_aggregation_reports_independent_failures_and_caps_output(example):
    data = valid(example, "rejected")
    data["evidence_attribution"] = {"L1": "unclear", "private": "unclear"}
    data["premises"] = {}
    data["novelty"]["evidence_refs"] = ["private"]
    data["alternative_explanations"] = [assess_statement("Arbitrary content", "private")] * 8
    data["unresolved_concerns"] = [assess_statement("Arbitrary content", "private")] * 8
    with pytest.raises(contract.CriticValidationError) as error:
        validate(example, data, "incomplete")
    assert error.value.count == 19 and len(error.value.entries) == MAX_CRITIC_VIOLATIONS
    assert error.value.entries[0].missing_aliases == ["L2", "R1"]
    assert error.value.entries[1].missing_premise_ids == ["P1"]
    assert {item.rule for item in error.value.entries} >= {"source_attribution", "premise_coverage", "invalid_novelty_citations"}
    assert not {item.rule for item in error.value.entries}.intersection({"novelty_without_primary_evidence", "rejection_without_objection"})
    assert all("private" not in item.model_dump_json() for item in error.value.entries)


@pytest.mark.parametrize("status", ["included", "unavailable", "omitted_for_budget"])
def test_feasibility_grounding_uses_only_the_actual_packed_summary(example, status):
    data = valid(example)
    data["feasibility_objections"][0]["grounding"] = "preliminary_assessment"
    if status == "included":
        validate(example, data, feasibility_status=status)
    else:
        with pytest.raises(contract.CriticValidationError, match="feasibility_grounding"):
            validate(example, data, feasibility_status=status)
    data["feasibility_objections"][0]["grounding"] = "unverified"
    validate(example, data, feasibility_status=status)


def test_missing_premise_does_not_cascade_into_its_dependent_objection(example):
    data = valid(example, "rejected")
    data["premises"] = {}
    data["material_objections"] = [objection("The winter study contradicts the supplied premise.", "R1",
                                              kind="contrary_evidence", premise_id="P1")]
    with pytest.raises(contract.CriticValidationError) as error:
        validate(example, data)
    assert [(entry.rule, entry.field) for entry in error.value.entries] == [("premise_coverage", "premises")]
