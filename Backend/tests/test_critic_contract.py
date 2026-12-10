"""Synthetic Phase 8 controls with traceable premises and predeclared outcomes."""

import copy
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.devils_advocate import contract, evaluator
from app.modules.devils_advocate.context import bounded_payload
from app.modules.devils_advocate.retrieval import claim_window
from app.schemas.devils_advocate import CriticOutput, CriticViolation, EvidenceItem, MAX_CRITIC_VIOLATIONS, RetrievalCoverage
from app.schemas.research_gaps import GapCategory
from scripts import critic_v4_pilot
from test_devils_advocate import issue, response_for


def coverage(status="complete", included=1):
    limitations = {"incomplete": ["query_failed"], "failed": ["retrieval_unavailable"]}
    return RetrievalCoverage(
        status=status, execution={"incomplete": "partial", "failed": "failed"}.get(status, "completed"),
        searched_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
        queries_planned=4, queries_completed={"incomplete": 3, "failed": 0}.get(status, 4),
        queries_at_limit=0, eligible_chunks=included, contextual_only_chunks=0, excluded_chunks=0,
        included_claims=included, limitations=limitations.get(status, []),
    )


def source(ref, paper, quote, *, chunk="bench", kind="trusted_claim", origin="original", **fields):
    trust = {"claim_id": f"claim-{ref}", "source_fingerprint": f"digest-{ref}", "category": "finding", "claim_text": quote}
    return EvidenceItem(reference=ref, paper_id=paper, chunk_id=chunk, page_number=2, quote=quote, kind=kind, origin=origin,
                        **(trust if kind == "trusted_claim" else {}), **fields)


def synthetic_control(verdict):
    """Return an immutable-by-convention pack and a separately specified mock scientific answer."""
    own = source("L1", "synthetic-bench",
                 "We observed calibration drift in spring bench tests with a stable supply and one instrument type.")
    qualifier = source("S1", "synthetic-bench",
                       "Power was stable throughout. These bench results may not transfer to field stations.",
                       kind="source_context")
    field = source("R1", "synthetic-field",
                   "At our winter field stations, we observed calibration drift using the same protocol and instrument type.",
                   origin="retrieved")
    secondary = source("L2", "synthetic-review",
                       "This review summarizes previously published experiments conducted in spring.")
    question = "Does the same calibration protocol transfer from spring bench tests to winter field stations?"
    premise = "The protocol produced measurable drift in spring bench tests with a stable supply."
    covered = "complete"
    if verdict == "rejected":
        question = "Has the protocol using this instrument type ever been used to measure drift at winter field stations?"
        premise = "The protocol and this instrument type have never been used to measure drift at winter field stations."
        covered = "incomplete"
    elif verdict == "insufficient_evidence":
        premise = "The calibration drift measurement is comparable across different power supplies and instrument types."
        field = field.model_copy(update={
            "quote": "Our winter field observations used an undocumented instrument configuration.",
            "claim_text": "Our winter field observations used an undocumented instrument configuration.",
        })
        covered = "incomplete"

    evidence = [own, secondary, qualifier, field]
    premises = {"P1": premise}
    links, qualifiers = {"P1": ["L1"]}, {"L1": ["S1"]}
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation", research_question=question,
                          unresolved_question=question, scope_limitations=["Spring bench and winter field conditions only."],
                          primary_category=GapCategory.methodological, limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=evidence[:-1], premises=premises, premise_sources=links,
                               qualifier_refs=qualifiers, feasibility=None)
    payload, packed, search, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=14000), [field],
                                                 coverage(covered, 0))

    data = response_for(payload, verdict)
    if verdict == "rejected":
        data["premises"]["P1"].update(status="refuted", refs=["R1"],
                                      rationale="The same protocol and instrument type were used at winter field stations.")
        data["issues"] = [issue("counterevidence", "decisive",
                                "The field study directly reports those winter measurements with the specified protocol and instrument.",
                                "R1", scope="same_scope", premise="P1")]
        data["sources"] = [{"reference": "R1", "role": "primary_observational"}]
    elif verdict == "supported":
        data["issues"] = [issue("prior_work", "context",
                                "The winter field study used the same instrument but did not compare with spring bench runs.",
                                "R1", scope="partially_overlapping")]
        data["sources"].append({"reference": "R1", "role": "primary_observational"})
        data["judgment"].update(reviewed_no_direct_match=False,
                                rationale="A within-instrument comparison would clarify seasonal transfer under stable power.")
    elif verdict == "insufficient_evidence":
        data["premises"]["P1"]["rationale"] = "Instrument configuration and power conditions were not matched or documented."
        data["issues"][0].update(
            rationale="The winter instrument configuration is undocumented, so the observations cannot separate season from setup.",
            refs=["R1"], action="Record the winter configuration and compare drift under matched instrument and power conditions.",
        )
        data["sources"] = [{"reference": "R1", "role": "study_limitation"}]
        data["judgment"]["rationale"] = "The reported data cannot establish comparability across power supplies and instrument types."
    return payload, packed, search, premises, links, qualifiers, data


def resolve(pack, data=None, *, anchors=None, search=None):
    payload, evidence, actual_search, premises, links, qualifiers, mock = pack
    return contract.resolve(
        CriticOutput.model_validate(mock if data is None else data), evidence, premises, search or actual_search,
        premise_sources=links, qualifier_refs=qualifiers,
        publication_groups=[[item.paper_id] for item in evidence if item.kind == "trusted_claim"],
        design_sources=anchors if anchors is not None else {"research_question": payload["research_question"]},
        prompt_aliases=contract.prompt_alias_kinds(payload),
    )


@pytest.mark.parametrize(("verdict", "novelty"), [
    ("supported", "partially_investigated"), ("requires_revision", "partially_investigated"),
    ("rejected", "insufficient_information"), ("insufficient_evidence", "insufficient_information"),
])
def test_predeclared_scientific_controls(verdict, novelty):
    pack = synthetic_control(verdict)
    result, details = resolve(pack)
    assert pack[0]["provenance_mode"] == "synthetic"
    assert result.verdict == verdict and result.novelty.status == novelty
    assert result.premises[0].premise == pack[3]["P1"]
    assert details.qualifier_refs == {"L1": ["S1"]}
    if verdict == "rejected":
        assert result.premises[0].status == "refuted" and result.verdict_reason.evidence_refs == ["R1"]
        assert result.evidence_attribution[0].role == "primary_observational"
        assert result.scientific_significance.evidence_refs == result.evidence_sufficiency.evidence_refs == []
    elif verdict == "supported":
        assert result.supporting_evidence_refs == ["L1"] and "stable power" in result.verdict_reason.rationale
    elif verdict == "requires_revision":
        assert result.recommended_revisions == [details.issues[0].action]
    else:
        assert result.premises[0].status == "unresolved" and details.issues[0].action


@pytest.mark.parametrize("case,question,premise,quote,qualifier,role,rationale,action", [
    ("survey_bias", "How much sampling bias did the difference between surveys establish?",
     "The statistically significant difference establishes sampling bias.",
     "The two surveys reported a statistically significant difference in the measured rate.",
     "The sampling designs changed across years. A real temporal change could also explain the difference.",
     "primary_observational", "A significant difference cannot distinguish sampling bias from real temporal change.",
     "Compare time periods in harmonized sampling frames or estimate both effects in a sensitivity analysis."),
    ("observation_window", "What additional post-intervention observations are needed to identify the change?",
     "The main limitation is insufficient post-intervention observations.",
     "The study collected four years of follow-up measurements.",
     "Only one baseline period was available before the intervention.",
     "study_methods", "The documented short interval was before intervention. The supplied evidence does not establish inadequate follow-up.",
     "Reframe the question around the length and reliability of the pre-intervention observations."),
    ("unchanged_policy", "How did the same treatment policy change affect the comparison region?",
     "The comparison region implemented the treatment policy change.",
     "The study compared treatment outcomes across two jurisdictions.",
     "The comparison region retained its existing policy throughout the study.",
     "study_methods", "The proposed comparison assumes an exposure that the qualifying passage says did not occur in that region.",
     "Treat the unchanged jurisdiction as a comparison setting or identify a documented intervention."),
    ("segmented_model", "Would separating external disruption from treatment policy effects fill the omitted analysis?",
     "The study did not attempt to separate disruption and policy effects.",
     "The investigators estimated segmented regressions with separate breakpoints.",
     "The breakpoints were included to distinguish the disruption from the treatment policy change.",
     "study_methods", "The reported method already attempted separation. Its intended purpose does not establish successful identification.",
     "Assess model identification and sensitivity to the breakpoints before proposing a distinct analysis."),
])
def test_scientific_objections_preserve_alternatives_scope_and_qualifiers(case, question, premise, quote, qualifier, role,
                                                                       rationale, action):
    evidence = [source("L1", "synthetic-study", quote),
                source("S1", "synthetic-study", qualifier, kind="source_context")]
    premises, links, qualifiers = {"P1": premise}, {"P1": ["L1"]}, {"L1": ["S1"]}
    data = {
        "premises": {"P1": {"material": True, "status": "unresolved", "rationale": rationale, "refs": ["L1"]}},
        "sources": [{"reference": "L1", "role": role}],
        "judgment": {"sufficiency": "uncertain", "significance": "unresolved",
                     "reviewed_no_direct_match": False, "rationale": rationale},
    }
    if case == "survey_bias":
        data["issues"] = [issue("blocker", "unresolved", rationale, "L1", premise="P1", action=action)]
        expected = "insufficient_evidence"
    else:
        data["issues"] = [issue("design", "repairable", rationale, "L1", premise="P1", action=action,
                                design={"anchor": "research_question", "excerpt": question,
                                        "requirement": "The question must match the documented setting and reported methods."})]
        expected = "requires_revision"
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation", research_question=question,
                          unresolved_question=question, scope_limitations=[],
                          primary_category=GapCategory.methodological, limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=evidence, premises=premises, premise_sources=links,
                               qualifier_refs=qualifiers, feasibility=None)
    payload, packed, search, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=16000), [], coverage(included=1))
    assert payload["evidence"][0]["quote"] == quote and payload["qualifier_passages"]["S1"]["quote"] == qualifier
    assert payload["evidence"][0]["qualifier_refs"] == ["S1"] and "unresolved_question" not in payload
    pack = (payload, packed, search, premises, links, qualifiers, data)
    result, details = resolve(pack)
    assert result.verdict == expected and result.premises[0].status == "unresolved"
    assert details.qualifier_refs == qualifiers and details.issues[0].action == action
    data["issues"][0]["refs"] = ["S1"]
    with pytest.raises(contract.CriticValidationError, match="invalid_evidence_reference"):
        resolve(pack)


def test_overlapping_windows_share_exact_source_text_and_preserve_publication_links():
    first = "The 2020 survey included only rural sites."
    second = "The 2022 survey also included urban sites."
    text = " ".join(["Observations came from separate field teams." * 5, first,
                     "The later team retained the original observation protocol.", second,
                     "The estimates may also reflect temporal changes." * 5])
    original = source("L1", "draft-record", first, surrounding_text=claim_window(text, first)[2])
    neighbor = source("R1", "draft-record", second, origin="retrieved", surrounding_text=claim_window(text, second)[2])
    revision = source("L2", "published-record", "Both runs used equivalent instruments.")
    question = "How did expanded coverage affect estimates over time?"
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation", research_question=question,
                          unresolved_question=question, scope_limitations=[],
                          primary_category=GapCategory.methodological, limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=[original, revision], premises={"P1": first},
                               premise_sources={"P1": ["L1"]}, qualifier_refs={}, feasibility=None)
    payload, included, search, _ = bounded_payload(
        prepared, SimpleNamespace(context_bytes=16000), [neighbor], coverage(included=0),
        source_texts={(original.paper_id, original.chunk_id, original.page_number): text},
        publications=[[original.paper_id, revision.paper_id]],
    )
    rows = {row["reference"]: row for row in payload["evidence"]}
    context = payload["source_excerpts"][rows["L1"]["context_ref"]]
    assert context in text and first in context and second in context
    assert rows["R1"]["context_ref"] == rows["L1"]["context_ref"]
    assert all("surrounding_text" not in rows[ref] for ref in ("L1", "R1"))
    assert rows["L1"]["quote"] == first and rows["R1"]["quote"] == second
    assert payload["publication_groups"] == [[rows["L1"]["paper_id"], rows["L2"]["paper_id"]]]
    assert included == [original, revision, neighbor] and search.omissions == {}


def test_token_pressure_keeps_exact_retrieved_claims_before_optional_surroundings():
    payload, evidence, search, premises, links, qualifiers, _ = synthetic_control("supported")
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation",
                          research_question=payload["research_question"], unresolved_question=payload["research_question"],
                          scope_limitations=[], primary_category=GapCategory.methodological, limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=evidence[:3], premises=premises,
                               premise_sources=links, qualifier_refs=qualifiers, feasibility=None)
    retrieved = evidence[-1].model_copy(update={"surrounding_text": "Nearby discussion. " * 100 + "[quoted span]"})
    packed, items, coverage_after, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=2300), [retrieved],
                                                       coverage(included=0))
    assert packed is not None and items == [*prepared.evidence, retrieved]
    assert {row["reference"]: row["quote"] for row in packed["evidence"]} == {
        row.reference: row.quote for row in items if row.kind == "trusted_claim"
    }
    assert packed["evidence"][0]["qualifier_refs"] == ["S1"]
    assert coverage_after.omissions == {"retrieved_surrounding_budget": 1}
    assert coverage_after.status == "incomplete" and "critic_context_budget" in coverage_after.limitations


@pytest.mark.parametrize(("alias", "kind"), [
    ("D1", "paper_alias"), ("S1", "qualifier_passage"), ("X1", "shared_excerpt"),
    ("P1", "premise_id"), ("R9", "unissued_alias"), ("r1", "case_variant"),
    ("[R1]", None), ("private study text", None),
])
def test_repeated_invalid_alias_in_premise_and_sources_is_safely_diagnosed(alias, kind):
    pack = synthetic_control("rejected")
    payload, *_, output = pack
    payload["source_excerpts"] = {"X1": "Example shared context."}
    payload["evidence"][0]["context_ref"] = "X1"
    output["premises"]["P1"]["refs"] = ["R1", alias]
    output["sources"].append({"reference": alias, "role": "unclear"})
    with pytest.raises(contract.CriticValidationError) as rejected:
        resolve(pack)
    errors = rejected.value.entries
    assert [entry.field for entry in errors] == ["premises.P1.refs", "sources"]
    for entry in errors:
        assert entry.rule == "invalid_evidence_reference" and entry.unexpected_reference_count == 1
        expected = [{"position": 1, "alias": alias, "kind": kind}] if kind else []
        assert entry.model_dump(mode="json")["unexpected_aliases"] == expected
        assert entry.unreported_reference_count == (0 if kind else 1)
        if kind is None:
            assert alias not in entry.model_dump_json()


def test_alias_diagnostics_cap_and_historical_count_only_record():
    pack = synthetic_control("rejected")
    aliases = ["R11", "R12", "R13", "R14", "R15", "R16"]
    output = pack[-1]
    output["premises"]["P1"]["refs"] += aliases
    output["sources"].extend({"reference": alias, "role": "unclear"} for alias in aliases)
    with pytest.raises(contract.CriticValidationError) as rejected:
        resolve(pack)
    for entry in rejected.value.entries:
        assert entry.unexpected_reference_count == 6
        assert [item.alias for item in entry.unexpected_aliases] == aliases[:4]
        assert entry.unreported_reference_count == 2
    old = CriticViolation(rule="invalid_evidence_reference", field="sources", unexpected_reference_count=1)
    assert old.unexpected_aliases == [] and old.unreported_reference_count is None


def test_qualifier_and_unused_source_inventory_remain_invalid():
    pack = synthetic_control("rejected")
    payload, *_, output = pack
    assert set(payload["qualifier_passages"]) == {"S1"}
    assert {row["reference"] for row in payload["evidence"]} == {"L1", "L2", "R1"}
    output["premises"]["P1"]["refs"].append("S1")
    output["sources"].extend({"reference": ref, "role": "unclear"} for ref in ("S1", "L1", "L2"))
    with pytest.raises(contract.CriticValidationError) as rejected:
        resolve(pack)
    premise_refs, sources, attribution = rejected.value.entries
    assert premise_refs.unexpected_aliases[0].alias == sources.unexpected_aliases[0].alias == "S1"
    assert attribution.rule == "source_attribution" and attribution.unexpected_reference_count == 2


@pytest.mark.parametrize("role", ["review_summary", "background_literature", "study_limitation", "unclear"])
def test_refutation_requires_direct_primary_witness_in_both_linked_judgments(role):
    pack = synthetic_control("rejected")
    data = pack[-1]
    data["sources"][0]["role"] = role
    # Even a separate cited primary finding cannot make a secondary overlap decisive.
    data["sources"].append({"reference": "L1", "role": "primary_experimental"})
    data["issues"][0]["refs"].append("L1")
    with pytest.raises(contract.CriticValidationError, match="primary_refutation") as error:
        resolve(pack)
    assert error.value.count == 2 and error.value.entries[1].field == "issues.0.refs"


def test_direct_counterevidence_conflicts_with_a_claim_of_no_relevant_match():
    pack = synthetic_control("rejected")
    pack[-1]["judgment"]["reviewed_no_direct_match"] = True
    with pytest.raises(contract.CriticValidationError, match="judgment_conflict"):
        resolve(pack, search=coverage())


@pytest.mark.parametrize("change,rule", [
    ("partial_refutation", "objection_basis"), ("uncited_support", "source_attribution"),
    ("context_citation", "invalid_evidence_reference"), ("paper_citation", "invalid_evidence_reference"),
    ("duplicate_citation", "invalid_evidence_reference"), ("uncited_role", "source_attribution"),
    ("missing_role", "source_attribution"), ("all_immaterial", "premise_materiality"),
    ("unsupported_original", "unsupported_positive_verdict"),
    ("partial_decisive", "novelty_scope"), ("conflicting_scope", "judgment_conflict"),
    ("linked_to_unknown", "objection_link"), ("conflicting_absence", "judgment_conflict"),
    ("no_refutation_issue", "unlisted_refutation"), ("no_blocker", "verdict_policy"),
    ("absence_as_refutation", "issue_impact"), ("blanket_blocker", "abstention_blocker"),
    ("sufficient_with_blocker", "abstention_conflict"), ("missing_revision", "revision_without_action"),
])
def test_incoherent_or_ungrounded_output_fails(change, rule):
    outcome = {"partial_refutation": "rejected", "no_refutation_issue": "rejected",
               "no_blocker": "insufficient_evidence", "absence_as_refutation": "insufficient_evidence",
               "blanket_blocker": "insufficient_evidence", "sufficient_with_blocker": "insufficient_evidence",
               "missing_revision": "requires_revision"}.get(change, "supported")
    pack = synthetic_control(outcome)
    data = pack[-1]
    premise, issue_row, judgment = data["premises"]["P1"], data["issues"][0], data["judgment"]
    if change == "partial_refutation":
        issue_row["scope"] = "partially_overlapping"
    elif change == "uncited_support":
        premise["refs"] = []
    elif change in {"context_citation", "paper_citation", "duplicate_citation"}:
        premise["refs"] += {"context_citation": ["S1"], "paper_citation": ["synthetic-bench"],
                            "duplicate_citation": ["L1"]}[change]
    elif change == "uncited_role":
        data["sources"].append({"reference": "L2", "role": "review_summary"})
    elif change == "missing_role":
        data["sources"].pop()
    elif change == "all_immaterial":
        premise["material"] = False
    elif change == "unsupported_original":
        premise["refs"] = ["R1"]
        data["sources"].pop(0)
    elif change == "partial_decisive":
        issue_row["impact"] = "decisive"
    elif change == "conflicting_scope":
        data["issues"].append(issue("prior_work", "decisive", "This field study used the same population and measure.",
                                   "R1", scope="same_scope"))
    elif change == "linked_to_unknown":
        issue_row["premise"] = "private-id"
    elif change == "conflicting_absence":
        judgment["reviewed_no_direct_match"] = True
    elif change in {"no_refutation_issue", "no_blocker"}:
        data["issues"] = []
        if change == "no_blocker":
            data["sources"] = []
    elif change == "absence_as_refutation":
        issue_row.update(impact="decisive", action=None)
    elif change == "blanket_blocker":
        issue_row["action"] = "More."
    elif change == "sufficient_with_blocker":
        judgment["sufficiency"] = "sufficient"
    elif change == "missing_revision":
        issue_row["action"] = None
    with pytest.raises(contract.CriticValidationError, match=rule) as error:
        resolve(pack)
    assert not error.value.structural and "private-id" not in str(error.value.entries)


def test_an_uncited_material_premise_stays_unresolved():
    pack = synthetic_control("supported")
    data = pack[-1]
    data["premises"]["P1"]["refs"] = []
    data["sources"].pop(0)
    with pytest.raises(contract.CriticValidationError, match="uncited_premise_verdict"):
        resolve(pack)


@pytest.mark.parametrize(("feature", "impact"), [
    ("Q", "decisive"), ("same instrument type and blinded external validation", "decisive"),
    ("same instrument type only", "decisive"), ("same instrument type only", "repairable"),
])
def test_design_objection_requires_substantive_exact_feature_requirement_and_consequence(feature, impact):
    pack = synthetic_control("supported")
    data = pack[-1]
    data["sources"].pop()
    data["issues"] = [issue("design", impact,
                            "Restricting measurements to one instrument prevents estimating between-model variability.",
                            design={"anchor": "proposed_observation", "excerpt": feature,
                                    "requirement": "Measure variability across instrument models."},
                            action="Use multiple instrument models with a matched calibration." if impact == "repairable" else None)]
    anchors = {"proposed_observation": "Use the same instrument type only for Q."}
    if feature != "same instrument type only":
        with pytest.raises(contract.CriticValidationError, match="design_mismatch"):
            resolve(pack, anchors=anchors)
    else:
        assert resolve(pack, anchors=anchors)[0].verdict == ("rejected" if impact == "decisive" else "requires_revision")


@pytest.mark.parametrize("status", ["complete", "empty", "incomplete", "failed"])
def test_no_match_requires_completed_coverage_and_never_resolves_explicit_scientific_blocker(status):
    pack = synthetic_control("insufficient_evidence")
    data = pack[-1]
    data["judgment"]["reviewed_no_direct_match"] = True
    if status == "failed":
        with pytest.raises(contract.CriticValidationError, match="verdict_policy"):
            resolve(pack, search=coverage(status, 0))
    else:
        result, _ = resolve(pack, search=coverage(status, int(status == "complete")))
        assert result.verdict == "insufficient_evidence"
        assert result.novelty.status == ("insufficient_information" if status == "incomplete" else "no_relevant_counterevidence")


@pytest.mark.parametrize("search", [coverage("incomplete"), coverage("empty", 0),
                                     coverage().model_copy(update={"queries_completed": 3}),
                                     coverage().model_copy(update={"limitations": ["critic_context_budget"]})])
def test_support_requires_coherent_nonempty_complete_search(search):
    with pytest.raises(contract.CriticValidationError, match="unsupported_positive_verdict"):
        resolve(synthetic_control("supported"), search=search)


def test_scope_qualifiers_and_long_premises_are_kept_server_side():
    text = "La dérive de mesure dépend des conditions déclarées. " * 30
    original = source("L1", "paper-a", text, surrounding_text="[quoted span] Scope A.")
    other = source("L2", "paper-b", text, surrounding_text="[quoted span] Scope B.")
    contextual = source("S1", "paper-a", text + "Scope A.", kind="source_context")
    premises = {"P1": text}
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation", research_question="Does the scope extend to winter?",
                          unresolved_question="Winter scope", primary_category=GapCategory.empirical, scope_limitations=[],
                          limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=[original, other, contextual], premises=premises, premise_sources={"P1": ["L1", "L2"]},
                               qualifier_refs={"L1": ["S1"]}, feasibility=None)
    omitted = source("R9", "paper-new", "å" * 3000, origin="retrieved")
    payload, packed, search, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=12000), [omitted], coverage())
    assert len(text) > 1200
    assert payload["original_premises"]["P1"] == {"text": text, "source_refs": ["L1", "L2"]}
    shown = {item["reference"]: item for item in payload["evidence"]}
    assert set(shown) == {"L1", "L2"} and search.status == "incomplete"
    assert payload["qualifier_passages"]["S1"]["quote"] == contextual.quote
    assert shown["L1"]["qualifier_refs"] == ["S1"] and "surrounding_text" not in shown["L1"]
    assert "qualifier_refs" not in shown["L2"] and shown["L2"]["surrounding_text"] == "[quoted span] Scope B."
    data = response_for(payload, "insufficient_evidence")
    result, details = resolve((payload, packed, search, premises, prepared.premise_sources, prepared.qualifier_refs, data))
    assert result.premises[0].premise == text and details.qualifier_refs == {"L1": ["S1"]}
    data["premises"]["P1"]["premise"] = "A different premise."
    with pytest.raises(ValidationError, match="Extra inputs"):
        CriticOutput.model_validate(data)


@pytest.mark.parametrize(("mutation", "subtype", "location"), [
    ("json", "invalid_json", "<root>"), ("missing", "missing", "judgment"),
    ("extra", "extra", "premises.P1.<key>"), ("invalid_status", "enum", "premises.P1.status"),
    ("invalid_bool", "type", "premises.P1.material"), ("duplicate", "duplicate_key", "premises.P1"),
    ("list_size", "bounds", "issues"),
])
def test_structural_failures_diagnose_only_known_keys_and_positions(mutation, subtype, location):
    _, _, _, premises, _, _, data = synthetic_control("supported")
    _, fmt = evaluator.request_contract(premises)
    if mutation == "missing":
        data.pop("judgment")
    elif mutation == "extra":
        data["premises"]["P1"]["private-field"] = "private-result"
    elif mutation == "invalid_status":
        data["premises"]["P1"]["status"] = "private-result"
    elif mutation == "invalid_bool":
        data["premises"]["P1"]["material"] = 1
    elif mutation == "list_size":
        data["issues"] *= 9
    raw = json.dumps(data)
    if mutation == "duplicate":
        raw = raw.replace('"P1": {', '"P1": {}, "P1": {"private-field": true, "private-field": false, ', 1)
    if mutation == "json":
        raw = "{private-result"
    with pytest.raises(contract.CriticValidationError) as error:
        contract.parse_response(raw, fmt["json_schema"]["schema"], premises)
    assert error.value.subtype == subtype and error.value.field_path == location
    assert "private" not in repr(error.value.entries)
    if mutation == "duplicate":
        assert error.value.count == 2 and error.value.entries[1].field == "premises.P1.<key>"


def test_scientific_diagnostics_bound_multiple_failures_without_leaking_citations():
    pack = synthetic_control("supported")
    data = copy.deepcopy(pack[-1])
    data["issues"] = [issue("alternative", "context", "Sampling differences could explain this result.", "private-ref")] * 8
    data["premises"]["P1"]["refs"].append("private-ref")
    data["sources"] += [{"reference": "private-ref", "role": "unclear"}] * 6
    # Each issue has a bad reference. The premise and source roster are independently invalid.
    with pytest.raises(contract.CriticValidationError) as error:
        resolve(pack, data)
    assert error.value.count >= 10
    assert len(error.value.entries) <= MAX_CRITIC_VIOLATIONS
    assert "private-ref" not in repr(error.value.entries)


def test_pilot_preview_and_low_headroom_cannot_contact_the_provider(monkeypatch, capsys):
    monkeypatch.setattr(critic_v4_pilot, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda *args: pytest.fail("Unexpected provider client"))
    assert critic_v4_pilot.main(["supported"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["provenance_mode"] == "synthetic"
    assert preview["estimated_total_tokens"] == preview["estimated_input_tokens"] + preview["reserved_completion_tokens"]
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--show-synthetic-output"])
    assert "requires --dispatch-synthetic" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--dispatch-synthetic", "--available-tokens", "1"])
    assert "quota headroom" in capsys.readouterr().err


def test_pilot_approved_path_sends_once_and_uses_production_validation(monkeypatch, capsys):
    settings = Settings(_env_file=None, llm_api_url="https://example.invalid", llm_api_key="fixture-key")
    monkeypatch.setattr(critic_v4_pilot, "get_settings", lambda: settings)
    calls = []

    class Client:
        def structured_completion(self, messages, response_format, **kwargs):
            calls.append((messages, response_format, kwargs))
            assert json.loads(messages[1]["content"])["provenance_mode"] == "synthetic"
            assert "refuted" not in messages[1]["content"]
            return json.dumps(synthetic_control("rejected")[-1])

    monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda *args: Client())
    assert critic_v4_pilot.main(["rejected", "--dispatch-synthetic", "--available-tokens", "32000"]) == 0
    assert len(calls) == 1 and calls[0][1] == {"type": "json_object"}
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["result"]["verdict"] == "rejected"
    assert report["contract_details"]["verdict_policy_version"] == "critic-verdict-v1"


@pytest.mark.parametrize("show", [False, True])
def test_pilot_can_display_only_the_selected_synthetic_message_before_validation(monkeypatch, capsys, show):
    key = "fixture-credential"
    settings = Settings(_env_file=None, llm_api_url="https://synthetic-fixture.invalid", llm_api_key=key,
                        critic_response_format="json_object", critic_max_retries=0)
    raw = json.dumps({"output": synthetic_control("supported")[-1], "echo": key})
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert key not in request.content.decode()
        return httpx.Response(200, json={"choices": [
            {"finish_reason": "stop", "message": {"content": raw, "reasoning": "provider reasoning"}},
            {"finish_reason": "stop", "message": {"content": "another choice"}},
        ], "usage": {"prompt_tokens": 1374, "completion_tokens": 473, "total_tokens": 1847}})

    monkeypatch.setattr(critic_v4_pilot, "get_settings", lambda: settings)
    arguments = ["supported", "--dispatch-synthetic", "--available-tokens", "6304"]
    if show:
        arguments.append("--show-synthetic-output")
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda settings: QwenClaimClient(settings, http_client))
        assert critic_v4_pilot.main(arguments) == 2

    assert len(calls) == 1
    messages = calls[0]["messages"]
    assert '"premises":{"P1"' in messages[0]["content"]
    assert "Cite only evidence[].reference in refs" in messages[0]["content"]
    assert set(json.loads(messages[1]["content"])["original_premises"]) == {"P1"}
    streams = capsys.readouterr()
    report = json.loads(streams.out.splitlines()[-1])
    assert report["failure_reason"] == "response_schema_rejected"
    assert report["validation"] == {
        "structural_failure": "missing", "rule": "response_schema_rejected", "location": "premises",
    }
    assert report["attempts"][0]["input_tokens"] == 1374
    assert report["attempts"][0]["estimated_input_tokens"] == json.loads(streams.out.splitlines()[0])["estimated_input_tokens"]
    assert key not in streams.out + streams.err and '"echo"' not in streams.out
    if show:
        assert json.loads(streams.err) == {"synthetic_model_content": raw.replace(key, "[redacted]")}
    else:
        assert streams.err == ""


def test_pilot_strict_comparison_gates_dispatch(monkeypatch, capsys):
    settings = Settings(_env_file=None, critic_model_name="qwen/qwen3.8-27b", critic_max_retries=0,
                        critic_response_format="json_schema", critic_max_completion_tokens=4096)
    monkeypatch.setattr(critic_v4_pilot, "get_settings", lambda: settings)
    monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda *args: pytest.fail("Unexpected provider client"))
    assert critic_v4_pilot.main(["supported", "--strict-schema-comparison"]) == 0
    sizing = json.loads(capsys.readouterr().out)
    assert sizing["response_format"] == "json_schema"
    assert sizing["reserved_completion_tokens"] == 4096

    dispatch = ["--dispatch-synthetic", "--available-tokens", str(sizing["estimated_total_tokens"])]
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", *dispatch])
    assert "requires --strict-schema-comparison" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--strict-schema-comparison", "--dispatch-synthetic", "--available-tokens", "1"])
    assert "quota headroom" in capsys.readouterr().err
    settings.critic_max_retries = 1
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--strict-schema-comparison", *dispatch])
    assert "zero retries" in capsys.readouterr().err
    settings.critic_max_retries = 0
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["rejected", "--strict-schema-comparison", *dispatch])
    assert "requires the supported fixture" in capsys.readouterr().err
    settings.critic_max_completion_tokens = 2048
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--strict-schema-comparison", *dispatch])
    assert "4096-token completion reserve" in capsys.readouterr().err


@pytest.mark.parametrize("decisive", [False, True])
def test_pilot_strict_dispatch_uses_the_same_fixture_and_scientific_validation(monkeypatch, capsys, decisive):
    settings = Settings(_env_file=None, llm_api_url="https://strict-fixture.invalid", llm_api_key="fixture-key",
                        critic_response_format="json_object", critic_max_completion_tokens=4096)
    payload, _, _, premises, _, _, mock = synthetic_control("supported")
    if decisive:
        mock["issues"][0]["impact"] = "decisive"
    raw = CriticOutput.model_validate(mock).model_dump_json()
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": raw}}]})

    monkeypatch.setattr(critic_v4_pilot, "get_settings", lambda: settings)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda settings: QwenClaimClient(settings, http_client))
        result = critic_v4_pilot.main([
            "supported", "--strict-schema-comparison", "--dispatch-synthetic", "--available-tokens", "8000",
            "--show-synthetic-output",
        ])

    assert len(calls) == 1
    request = calls[0]
    instructions, response_format = evaluator.request_contract(premises)
    assert request["response_format"] == response_format and request["response_format"]["json_schema"]["strict"] is True
    assert request["model"] == "qwen/qwen3.8-27b" and request["max_completion_tokens"] == 4096
    assert request["messages"][0]["content"] == instructions
    assert json.loads(request["messages"][1]["content"]) == payload
    streams = capsys.readouterr()
    assert json.loads(streams.err) == {"synthetic_model_content": raw}
    report = json.loads(streams.out.splitlines()[-1])
    if decisive:
        assert result == 2 and report["failure_reason"] == "scientific_validation_rejected"
        assert report["validation"] == {
            "rule": "novelty_scope", "location": "issues.0.scope", "structural_failure": None,
        }
    else:
        assert result == 0 and report["result"]["verdict"] == "supported"
