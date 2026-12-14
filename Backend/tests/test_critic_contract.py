"""Offline controls for evidence-linked advisory reviews."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.devils_advocate import contract, evaluator
from app.modules.devils_advocate.context import bounded_payload
from app.modules.devils_advocate.retrieval import claim_window
from app.schemas.devils_advocate import CriticOutput, CriticViolation, EvidenceItem, RetrievalCoverage
from app.schemas.research_gaps import GapCategory
from scripts import critic_v4_pilot
from test_devils_advocate import response_for, review_note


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


def synthetic_control(verdict, *, debate=False):
    """Provide a scoped question, original context and one observational result."""
    original = source("L1", "synthetic-bench",
                      "We observed calibration drift in spring bench tests with a stable supply and one instrument type.")
    qualifier = source("S1", "synthetic-bench",
                       "Power was stable throughout. These bench results may not transfer to field stations.",
                       kind="source_context")
    review = source("L2", "synthetic-review", "This review summarizes previously published spring experiments.")
    field = source("R1", "synthetic-field",
                   "At our winter field stations, we observed drift using the same protocol and instrument type.",
                   origin="retrieved")
    question = "Does the same calibration protocol transfer from spring bench tests to winter field stations?"
    premise = "The protocol produced measurable drift in spring bench tests with a stable supply."
    status = "complete"
    if verdict == "requires_revision":
        question = "Has this instrument type ever been used to measure drift at winter field stations?"
        premise = "The instrument has never been used to measure drift at winter field stations."
        status = "incomplete"
    elif verdict == "insufficient_evidence":
        premise = "The calibration measurement is comparable across different power supplies and instruments."
        quote = "Our winter field observations used an undocumented instrument configuration."
        field = field.model_copy(update={"quote": quote, "claim_text": quote})
        status = "incomplete"

    premises = {"P1": premise}
    links, qualifiers = {"P1": ["L1"]}, {"L1": ["S1"]}
    gap = SimpleNamespace(provenance_mode="synthetic", discovery_pathway="limitation", research_question=question,
                          unresolved_question=question, scope_limitations=["Spring bench and winter field conditions only."],
                          primary_category=GapCategory.methodological, limitation_analysis=None)
    prepared = SimpleNamespace(gap=gap, evidence=[original, review, qualifier], premises=premises, premise_sources=links,
                               qualifier_refs=qualifiers, feasibility=None)
    payload, packed, search, _ = bounded_payload(prepared, SimpleNamespace(context_bytes=14000), [field],
                                                 coverage(status, 0), debate=debate)

    output = response_for(payload, verdict)
    if verdict == "requires_revision":
        output["concerns"] = [review_note("The winter field study already used this instrument and protocol.", "R1")]
        output["improvements"] = ["Ask whether matching supply conditions changes the size of the observed drift."]
    elif verdict == "supported":
        output["concerns"] = [
            review_note("The two studies share a protocol but do not isolate the effect of season under stable power.", "L1", "R1"),
            review_note("Instrument aging could also explain a difference."),
        ]
        output["improvements"] = ["Compare spring and winter under matched supply and instrument conditions."]
    return payload, packed, search, premises, links, qualifiers, output


def resolve(pack):
    payload, evidence, _, _, _, qualifiers, output = pack
    return contract.resolve(
        CriticOutput.model_validate(output), evidence, qualifier_refs=qualifiers,
        publication_groups=[[item.paper_id] for item in evidence if item.kind == "trusted_claim"],
        payload=payload,
    )


@pytest.mark.parametrize("verdict", ["supported", "requires_revision", "insufficient_evidence"])
def test_advisory_reviews_keep_evidence_links_without_classifying_the_argument(verdict):
    pack = synthetic_control(verdict)
    result, details = resolve(pack)
    assert result.verdict == verdict and result.recommended_revisions == pack[-1]["improvements"]
    assert result.concerns[0].evidence_refs == pack[-1]["concerns"][0]["refs"]
    assert result.concerns[0].basis == "evidence"
    assert details.qualifier_refs == {"L1": ["S1"]}
    assert "novelty" not in result.model_dump()
    if verdict == "supported":
        assert result.concerns[1].basis == "logical_reasoning" and result.concerns[1].evidence_refs == []


def test_optional_and_repeated_citations_are_assembled_without_an_inventory():
    pack = synthetic_control("supported")
    output = pack[-1]
    output["summary"].pop("refs")
    output["concerns"][0]["refs"] = ["L1", "R1", "L1"]
    result, _ = resolve(pack)
    assert result.verdict_reason.basis == "logical_reasoning" and result.verdict_reason.evidence_refs == []
    assert result.concerns[0].evidence_refs == ["L1", "R1"]
    assert "context_refs" not in result.concerns[0].model_dump(mode="json")


def test_supplied_qualifiers_are_attributed_separately_from_trusted_claims():
    pack = synthetic_control("supported")
    output = pack[-1]
    output["summary"]["refs"] = ["S1", "S1"]
    output["concerns"][0]["refs"] = ["S1", "L1", "R1", "S1"]
    result, details = resolve(pack)
    assert result.verdict_reason.basis == "contextual_evidence"
    assert result.verdict_reason.evidence_refs == []
    assert result.verdict_reason.model_dump(mode="json")["context_refs"] == ["S1"]
    assert result.concerns[0].basis == "evidence"
    assert result.concerns[0].evidence_refs == ["L1", "R1"]
    assert result.concerns[0].context_refs == ["S1"]
    assert details.qualifier_refs == {"L1": ["S1"]}


def test_reference_must_be_in_both_the_request_and_the_resolved_evidence():
    pack = synthetic_control("supported")
    payload, evidence, *_, output = pack
    payload["evidence"] = [row for row in payload["evidence"] if row["reference"] != "R1"]
    evidence[:] = [row for row in evidence if row.reference != "S1"]
    output["summary"]["refs"] = ["R1", "S1"]
    output["concerns"][0]["refs"] = ["L1"]
    with pytest.raises(contract.CriticValidationError) as rejected:
        resolve(pack)
    assert rejected.value.entries[0].field == "summary.refs"
    assert rejected.value.entries[0].unexpected_reference_count == 2


@pytest.mark.parametrize(("alias", "kind"), [
    ("D1", "paper_alias"), ("S1", "qualifier_passage"), ("X1", "unissued_alias"),
    ("P4", "unissued_alias"), ("R9", "unissued_alias"), ("r1", "case_variant"),
    ("[R1]", None), ("private study text", None),
])
def test_invented_and_unavailable_aliases_are_rejected_in_each_note(alias, kind):
    pack = synthetic_control("requires_revision")
    payload, *_, output = pack
    payload["qualifier_passages"].clear()
    for note in (output["summary"], output["concerns"][0]):
        note["refs"].append(alias)
    with pytest.raises(contract.CriticValidationError, match="invalid_evidence_reference") as rejected:
        resolve(pack)
    assert [entry.field for entry in rejected.value.entries] == ["summary.refs", "concerns.0.refs"]
    for entry in rejected.value.entries:
        assert entry.unexpected_reference_count == 1
        expected = [{"position": 1, "alias": alias, "kind": kind}] if kind else []
        assert entry.model_dump(mode="json")["unexpected_aliases"] == expected
        assert entry.unreported_reference_count == (0 if kind else 1)
        if kind is None:
            assert alias not in entry.model_dump_json()


def test_alias_diagnostics_cap_and_historical_count_only_record():
    pack = synthetic_control("requires_revision")
    aliases = ["R11", "R12", "R13", "R14", "R15", "R16"]
    pack[-1]["summary"]["refs"].extend(aliases)
    with pytest.raises(contract.CriticValidationError) as rejected:
        resolve(pack)
    entry, = rejected.value.entries
    assert entry.unexpected_reference_count == 6
    assert [item.alias for item in entry.unexpected_aliases] == aliases[:4]
    assert entry.unreported_reference_count == 2
    old = CriticViolation(rule="invalid_evidence_reference", field="sources", unexpected_reference_count=1)
    assert old.unexpected_aliases == [] and old.unreported_reference_count is None


@pytest.mark.parametrize(("raw", "subtype", "field"), [
    ('{private', "invalid_json", "<root>"),
    ('{"recommendation":"confirmed_discovery"}', "enum", "recommendation"),
    ('{"recommendation":"revise"}', "missing", "summary"),
    ('{"summary":{},"summary":{"private":1,"private":2}}', "duplicate_key", "summary"),
    ('{"recommendation":"revise","summary":{"rationale":"Keep scope"},"concerns":[],"improvements":[]}', "bounds", "concerns"),
    ('{"recommendation":"revise","summary":{"rationale":"Keep scope"},"concerns":[{"rationale":"Control the season"}],'
     '"improvements":["Match samples"],"private":"raw"}',
     "extra", "<key>"),
])
def test_structural_failures_report_sanitized_paths(raw, subtype, field):
    _, fmt = evaluator.request_contract()
    with pytest.raises(contract.CriticValidationError) as rejected:
        contract.parse_response(raw, fmt["json_schema"]["schema"])
    error = rejected.value
    assert (error.subtype, error.field_path) == (subtype, field)
    assert "private" not in repr(error.entries)
    if subtype == "duplicate_key":
        assert error.count == 2 and error.entries[-1].field == "summary.<key>"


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
    shared, = payload["shared_context"]
    context = shared["text"]
    assert context in text and first in context and second in context
    assert shared["evidence_refs"] == ["L1", "R1"]
    assert "original_premises" not in payload and "source_excerpts" not in payload
    assert not payload["candidate_statements"]  # Its exact content is already in L1.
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
    assert payload["candidate_statements"] == [{"text": text, "source_refs": ["L1", "L2"]}]
    shown = {item["reference"]: item for item in payload["evidence"]}
    assert set(shown) == {"L1", "L2"} and search.status == "incomplete"
    assert payload["qualifier_passages"]["S1"]["quote"] == contextual.quote
    assert shown["L1"]["qualifier_refs"] == ["S1"] and "surrounding_text" not in shown["L1"]
    assert "qualifier_refs" not in shown["L2"] and shown["L2"]["surrounding_text"] == "[quoted span] Scope B."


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
            assert "recommendation" not in json.loads(messages[1]["content"])
            return json.dumps(synthetic_control("requires_revision")[-1])

    monkeypatch.setattr(critic_v4_pilot, "QwenClaimClient", lambda *args: Client())
    assert critic_v4_pilot.main(["requires_revision", "--dispatch-synthetic", "--available-tokens", "32000"]) == 0
    assert len(calls) == 1 and calls[0][1] == {"type": "json_object"}
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["result"]["verdict"] == "requires_revision"
    assert report["contract_details"]["version"] == "critic-review-v1"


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
    assert '"summary":"$ReviewNote"' in messages[0]["content"]
    assert "Copy only evidence[].reference or qualifier_passages keys into refs" in messages[0]["content"]
    assert "original_premises" not in json.loads(messages[1]["content"])
    streams = capsys.readouterr()
    report = json.loads(streams.out.splitlines()[-1])
    assert report["failure_reason"] == "response_schema_rejected"
    assert report["validation"] == {
        "structural_failure": "missing", "rule": "response_schema_rejected", "location": "recommendation",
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
        critic_v4_pilot.main(["requires_revision", "--strict-schema-comparison", *dispatch])
    assert "requires the supported fixture" in capsys.readouterr().err
    settings.critic_max_completion_tokens = 2048
    with pytest.raises(SystemExit, match="2"):
        critic_v4_pilot.main(["supported", "--strict-schema-comparison", *dispatch])
    assert "4096-token completion reserve" in capsys.readouterr().err


@pytest.mark.parametrize("invented_alias", [False, True])
def test_pilot_strict_dispatch_uses_the_same_fixture_and_scientific_validation(monkeypatch, capsys, invented_alias):
    settings = Settings(_env_file=None, llm_api_url="https://strict-fixture.invalid", llm_api_key="fixture-key",
                        critic_response_format="json_object", critic_max_completion_tokens=4096)
    payload, _, _, _, _, _, mock = synthetic_control("supported")
    if invented_alias:
        mock["concerns"][0]["refs"] = ["R9"]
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
    instructions, response_format = evaluator.request_contract()
    assert request["response_format"] == response_format and request["response_format"]["json_schema"]["strict"] is True
    assert request["model"] == "qwen/qwen3.8-27b" and request["max_completion_tokens"] == 4096
    assert request["messages"][0]["content"] == instructions
    assert json.loads(request["messages"][1]["content"]) == payload
    streams = capsys.readouterr()
    assert json.loads(streams.err) == {"synthetic_model_content": raw}
    report = json.loads(streams.out.splitlines()[-1])
    if invented_alias:
        assert result == 2 and report["failure_reason"] == "scientific_validation_rejected"
        assert report["validation"]["rule"] == "invalid_evidence_reference"
        assert report["validation"]["location"] == "concerns.0.refs"
        assert report["validation"]["violations"][0]["unexpected_aliases"][0]["alias"] == "R9"
    else:
        assert result == 0 and report["result"]["verdict"] == "supported"
