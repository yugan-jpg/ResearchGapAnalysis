"""Critique saved candidates, preserving source versions and assessment history."""

from dataclasses import dataclass
from math import ceil

from pydantic import ValidationError
from pymongo import timeout

from app.modules.claim_extraction.errors import (
    ClaimExtractionError, ClaimStorageError, LLMConfigurationError, LLMProviderError,
)
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.claim_extraction.usage import quota_provider
from app.modules.contradiction_detection.repository import _digest
from app.modules.devils_advocate import evaluator
from app.modules.devils_advocate.repository import CriticRepository
from app.modules.devils_advocate.retrieval import claim_evidence, evidence_current, focused_queries, retrieval_config, retrieve
from app.modules.feasibility_checker.service import FeasibilityService, candidate_fingerprint
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable, _payload_size, select_evidence
from app.modules.research_gap_analysis.jobs import WorkInProgress, failure_reason
from app.modules.research_gap_analysis.limitation import select_limitation_evidence
from app.modules.research_gap_analysis.llm import structured
from app.modules.research_gap_analysis.service import GapService
from app.schemas.devils_advocate import CriticAssessment, CriticAssessmentList, CriticResult, EvidenceItem
from app.schemas.research_gaps import Assessment, GapRecord

_UNLOADED = object()

class CriticNotFound(ValueError):
    pass


@dataclass(frozen=True)
class CriticInput:
    gap: GapRecord
    candidate_fingerprint: str
    fingerprint: str
    premises: dict[str, str]
    evidence: list[EvidenceItem]
    feasibility: Assessment | None


def _premises(gap):
    texts = [gap.description, *(assertion.text for assertion in gap.assertions)]
    if analysis := gap.limitation_analysis:
        texts.extend([analysis.affected_inference, analysis.why_unresolved, *analysis.unsupported_assumptions])
    return {f"P{i}": text for i, text in enumerate(dict.fromkeys(texts), 1) if text.strip()}


def _public_evidence(item):
    return item.model_dump(mode="json", exclude_none=True, exclude={"source_fingerprint"})


def _assessment_fingerprint(input_key, evidence, coverage, config, feasibility_status, feasibility_id):
    return _digest([input_key, [item.model_dump(mode="json") for item in evidence],
                    coverage.model_dump(mode="json", exclude={"searched_at"}), config.model_dump(mode="json"),
                    feasibility_status, feasibility_id])


def _bounded_payload(prepared, config, retrieved, coverage):
    gap = prepared.gap
    trusted = [item for item in prepared.evidence if item.kind == "trusted_claim"]
    context = [item for item in prepared.evidence if item.kind == "source_context"]
    included = trusted.copy()
    payload = {
        "provenance_mode": gap.provenance_mode, "discovery_pathway": gap.discovery_pathway,
        "research_question": gap.research_question, "unresolved_question": gap.unresolved_question,
        "gap_category": gap.primary_category.value, "scope_limitations": gap.scope_limitations,
        "proposed_observation": gap.limitation_analysis.observable_outcome if gap.limitation_analysis else None,
        "original_premises": prepared.premises, "retrieval_coverage": coverage.model_dump(mode="json"),
        "evidence": [_public_evidence(item) for item in trusted], "feasibility": None,
        "feasibility_status": "omitted_for_budget" if prepared.feasibility else "unavailable",
    }
    # Reserve space for the coverage update. Whole citations are included or omitted together.
    if _payload_size(payload) > config.context_bytes - 160:
        coverage.status = "incomplete" if coverage.status != "failed" else "failed"
        coverage.limitations.append("critic_context_budget")
        return None, [], coverage, payload["feasibility_status"]

    for item in (*retrieved, *context):
        payload["evidence"].append(_public_evidence(item))
        if _payload_size(payload) > config.context_bytes - 160:
            payload["evidence"].pop()
            if item.origin == "retrieved":
                coverage.status = "incomplete"
            if "critic_context_budget" not in coverage.limitations:
                coverage.limitations.append("critic_context_budget")
            continue
        included.append(item)
        if item.origin == "retrieved":
            coverage.included_claims += 1
    payload["retrieval_coverage"] = coverage.model_dump(mode="json")

    if prepared.feasibility:
        payload["feasibility"] = prepared.feasibility.result.model_dump(mode="json")
        if _payload_size(payload) <= config.context_bytes:
            payload["feasibility_status"] = "included"
        else:
            payload["feasibility"] = None
    return payload, included, coverage, payload["feasibility_status"]


class CriticService:
    def __init__(self, database, settings, client=None, embedder=None):
        self.db, self.settings = database, settings
        self.repo = CriticRepository(database, settings)
        self.gaps = GapService(database, settings)
        self.feasibility = FeasibilityService(database, settings)
        self.transport = evaluator.provider_settings(settings)
        self._use_configured_transport = client is None
        self.client = client if client is not None else QwenClaimClient(self.transport)
        self.embedder = embedder
        self.config = retrieval_config(settings)

    def _prepare(self, gap_id, mode):
        try:
            gap = self.gaps.get(gap_id, mode)
            if gap is None:
                raise CriticNotFound("Candidate not found.")
            if not gap.current:
                raise EvidenceUnavailable("The selected candidate is not current.", "stale_evidence")
            original = self._original_evidence(gap)
        except (KeyError, TypeError, ValidationError) as error:
            raise EvidenceUnavailable("The selected candidate or its evidence is invalid.", "invalid_evidence_selection") from error

        fingerprint = candidate_fingerprint(gap)
        stored = self.db.feasibility_assessments.find_one(
            {"gap_id": gap_id, "provenance_mode": mode, "status": "completed", "candidate_fingerprint": fingerprint},
            sort=[("updated_at", -1), ("_id", -1)])
        try:
            feasibility = self.feasibility.present(stored) if stored else None
        except (KeyError, ValidationError):
            feasibility = None
        if feasibility and not feasibility.current:
            feasibility = None
        feasibility_key = [feasibility.assessment_id, feasibility.result_fingerprint] if feasibility else None
        key = _digest([gap_id, mode, fingerprint, [item.model_dump(mode="json") for item in original],
                       feasibility_key, self.config.model_dump(mode="json"), evaluator.evaluator_fingerprint(self.transport)])
        return CriticInput(gap, fingerprint, key, _premises(gap), original, feasibility)

    def _original_evidence(self, gap):
        if gap.discovery_pathway == "comparison":
            selected, _, fingerprint = select_evidence(self.db, self.settings, gap.comparison_ids, gap.provenance_mode)
            sources = [source for comparison in selected["comparisons"] for source in comparison["sources"]]
            context = []
        else:
            selected, _, fingerprint = select_limitation_evidence(self.db, self.settings, gap.claim_refs, gap.provenance_mode)
            sources = selected["trusted_claims"]
            context = [EvidenceItem(origin="original", kind="source_context", **{
                key: value for key, value in source.items() if key != "evidence_type"
            }) for source in selected["source_passages"] if source["reference"] in gap.qualifying_refs]
        if fingerprint != gap.evidence_fingerprint:
            raise EvidenceUnavailable("The candidate source evidence changed.", "stale_evidence")
        items = [claim_evidence(self.db, source, reference=source["reference"], origin="original",
                                comparison_id=source.get("comparison_id")) for source in sources]
        if not items or any(item is None for item in items):
            raise EvidenceUnavailable("Original trusted evidence is unavailable or changed.", "stale_evidence")
        return items + context

    def _fresh_input(self, gap_id, mode):
        try:
            return self._prepare(gap_id, mode)
        except (EvidenceUnavailable, CriticNotFound):
            return None

    def _still_current(self, prepared, evidence):
        with timeout(self.config.timeout_seconds):
            current = self._fresh_input(prepared.gap.gap_id, prepared.gap.provenance_mode)
            return (current is not None and current.fingerprint == prepared.fingerprint
                    and evidence_current(self.db, [item for item in evidence if item.origin == "retrieved"],
                                         prepared.gap.provenance_mode))

    def assess(self, gap_id, mode, reevaluate_from=None):
        prior = self.repo.get(reevaluate_from, mode) if reevaluate_from else None
        if reevaluate_from and (not prior or prior["gap_id"] != gap_id):
            raise CriticNotFound("Prior assessment not found for this candidate.")
        if prior and prior["status"] == "processing":
            raise WorkInProgress("Finish or retry the in-progress assessment before reevaluating it.")
        prepared = self._prepare(gap_id, mode)
        latest = self.repo.latest(prepared.fingerprint)
        revision = latest["revision"] if latest else 0
        parent = latest.get("reevaluated_from") if latest else reevaluate_from
        if prior and prior["input_fingerprint"] == prepared.fingerprint:
            revision = prior["revision"] + 1
            parent = reevaluate_from

        fields = {
            "gap_id": gap_id, "provenance_mode": mode, "discovery_pathway": prepared.gap.discovery_pathway,
            "candidate_fingerprint": prepared.candidate_fingerprint, "reevaluated_from": parent,
            "model_name": self.transport.llm_model_name, "provider": quota_provider(self.transport.llm_api_url),
            "prompt_version": evaluator.PROMPT_VERSION, "original_premises": prepared.premises,
            "retrieval_config": self.config.model_dump(mode="python"),
        }
        job, owner = self.repo.reserve(prepared.fingerprint, revision, fields)
        if not owner:
            return self.present(job, prepared), True

        values = {}
        try:
            if self._use_configured_transport:
                evaluator.validate_provider(self.transport)
            queries = focused_queries(prepared.gap, prepared.premises, self.config.max_queries)
            retrieved, coverage = retrieve(self.db, self.settings, self.config, mode, queries, prepared.evidence, self.embedder)
            payload, evidence, coverage, feasibility_status = _bounded_payload(prepared, self.config, retrieved, coverage)
            feasibility_id = prepared.feasibility.assessment_id if feasibility_status == "included" else None
            values = {
                "evidence": [item.model_dump(mode="python") for item in evidence], "retrieval": coverage.model_dump(mode="python"),
                "assessment_fingerprint": _assessment_fingerprint(prepared.fingerprint, evidence, coverage, self.config,
                                                                  feasibility_status, feasibility_id),
                "feasibility_status": feasibility_status, "feasibility_assessment_id": feasibility_id,
            }
            if coverage.status == "failed":
                values.update(status="unavailable", failure_reason="retrieval_unavailable")
            elif payload is None:
                values.update(status="incomplete", failure_reason="critic_context_budget")
            elif not self._still_current(prepared, evidence):
                values.update(status="stale", failure_reason="stale_evidence")
            else:
                result = structured(self.client, self.transport, CriticResult, "gap_critique", evaluator.INSTRUCTIONS, payload,
                                    lambda parsed: evaluator.validate_result(parsed, evidence, prepared.premises, coverage),
                                    assessment_timeout_seconds=self.transport.llm_timeout_seconds,
                                    assessment_name="devil's advocate assessment",
                                    json_mode=self.settings.critic_response_format == "json_object",
                                    completion_options={"max_completion_tokens": self.settings.critic_max_completion_tokens,
                                                        "completion_token_field": self.settings.critic_completion_token_field})
                if self._still_current(prepared, evidence):
                    data = result.model_dump(mode="json")
                    values.update(status="completed", result=data, result_fingerprint=_digest(data), failure_reason=None)
                else:
                    values.update(status="stale", failure_reason="stale_evidence")
        except ClaimExtractionError as error:
            unavailable = isinstance(error, (LLMConfigurationError, LLMProviderError))
            values.update(status="unavailable" if unavailable else "failed", failure_reason=failure_reason(error))
            retry_after = getattr(error, "retry_after", None)
            if retry_after is not None:
                values["retry_after_seconds"] = ceil(retry_after)
        except Exception as error:
            self.repo.finish(job, {**values, "status": "failed", "failure_reason": failure_reason(error)})
            raise

        try:
            CriticAssessment.model_validate({**job, **values, "current": values["status"] == "completed"})
        except ValidationError as error:
            self.repo.finish(job, {"status": "failed", "failure_reason": "internal_failure"})
            raise ClaimStorageError("The critique could not be validated for storage.") from error
        # Revalidate a completed response on the write path as well as subsequent API reads.
        return self.present(self.repo.finish(job, values)), False

    def present(self, record, prepared=_UNLOADED):
        try:
            assessment = CriticAssessment.model_validate({**record, "current": record["status"] == "completed"})
        except (ValidationError, KeyError) as error:
            raise ClaimStorageError("The stored critique is invalid.") from error
        papers = {item.paper_id for item in assessment.evidence}
        if papers and self.db.papers.count_documents({"paper_id": {"$in": list(papers)},
                                                       "provenance": assessment.provenance_mode}) != len(papers):
            if assessment.current:
                return assessment.model_copy(update={"status": "stale", "current": False, "result": None,
                                                     "evidence": [], "failure_reason": "source_provenance_changed"})
            return assessment.model_copy(update={"evidence": []})
        if not assessment.current:
            return assessment
        if (record.get("result_fingerprint") != _digest(assessment.result.model_dump(mode="json"))
            or assessment.assessment_fingerprint != _assessment_fingerprint(
                record["input_fingerprint"], assessment.evidence, assessment.retrieval, assessment.retrieval_config,
                assessment.feasibility_status, assessment.feasibility_assessment_id)):
            return assessment.model_copy(update={"status": "stale", "current": False, "result": None,
                                                 "evidence": [], "failure_reason": "invalid_stored_result"})
        if prepared is _UNLOADED:
            prepared = self._fresh_input(assessment.gap_id, assessment.provenance_mode)
        if self.repo.has_newer_completed(record):
            return assessment.model_copy(update={"status": "stale", "current": False,
                                                 "failure_reason": "superseded_assessment"})
        if (prepared is not None and prepared.fingerprint == record["input_fingerprint"]
            and prepared.premises == assessment.original_premises
            and evidence_current(self.db, [item for item in assessment.evidence if item.origin == "retrieved"],
                                 assessment.provenance_mode)):
            return assessment
        return assessment.model_copy(update={"status": "stale", "current": False, "failure_reason": "stale_evidence"})

    def get(self, assessment_id, mode, gap_id=None):
        record = self.repo.get(assessment_id, mode)
        if not record or (gap_id is not None and record["gap_id"] != gap_id):
            raise CriticNotFound("Assessment not found.")
        return self.present(record)

    def list(self, gap_id, mode, status, verdict, after, limit):
        if not self.db.research_gaps.find_one({"gap_id": gap_id, "provenance_mode": mode}, {"_id": 1}):
            raise CriticNotFound("Candidate not found.")
        rows, next_after = self.repo.page(gap_id, mode, status, verdict, after, limit)
        prepared = self._fresh_input(gap_id, mode) if any(row["status"] == "completed" for row in rows) else None
        items = [self.present(row, prepared) for row in rows]
        return CriticAssessmentList(items=[item for item in items if (status is None or item.status == status)
                                          and (verdict is None or (item.result and item.result.verdict == verdict))],
                                    limit=limit, next_after=next_after)
