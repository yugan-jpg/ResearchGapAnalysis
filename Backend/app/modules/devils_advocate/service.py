"""Critique saved candidates, preserving source versions and assessment history."""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from math import ceil
from typing import get_args

from pydantic import ValidationError
from pymongo import timeout

from app.modules.claim_extraction.errors import (
    ClaimExtractionError, ClaimStorageError, LLMConfigurationError, LLMProviderError, LLMRateLimitError, PaperNotFoundError,
)
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.claim_extraction.selection import publication_groups
from app.modules.claim_extraction.usage import quota_provider
from app.modules.contradiction_detection.repository import _digest
from app.modules.devils_advocate import contract, evaluator, rebuttal
from app.modules.devils_advocate.context import bounded_payload, shared_source_texts
from app.modules.devils_advocate.repository import CriticRepository
from app.modules.devils_advocate.retrieval import (
    claim_evidence, evidence_current, focused_queries, retrieval_config, retrieve, stage_time,
)
from app.modules.feasibility_checker.service import FeasibilityService, candidate_fingerprint
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable, select_evidence
from app.modules.research_gap_analysis.jobs import WorkInProgress, failure_reason
from app.modules.research_gap_analysis.limitation import select_limitation_evidence
from app.modules.research_gap_analysis.llm import structured
from app.modules.research_gap_analysis.service import GapService
from app.schemas.devils_advocate import (
    CriticAssessment, CriticAssessmentList, CriticAttempt, CriticDebate, CriticDiagnostics, CriticOutput, CriticReviewDetails,
    CriticRule, CriticV4Details, EvidenceItem,
)
from app.schemas.research_gaps import Assessment, GapRecord

logger = logging.getLogger(__name__)
_UNLOADED = object()
_LEGACY_COVERAGE_FIELDS = {
    "status", "scope", "corpus_freshness", "queries_planned", "queries_completed", "queries_at_limit",
    "eligible_chunks", "contextual_only_chunks", "excluded_chunks", "included_claims", "limitations",
}
_VALIDATION_RULES = set(get_args(CriticRule)) | {
    "response_schema_rejected", "malformed_provider_response",
    "truncated_response", "provider_json_validate_failed",
}

class CriticNotFound(ValueError):
    pass


@dataclass(frozen=True)
class CriticInput:
    gap: GapRecord
    candidate_fingerprint: str
    fingerprint: str
    premises: dict[str, str]
    premise_sources: dict[str, list[str]]
    qualifier_refs: dict[str, list[str]]
    evidence: list[EvidenceItem]
    feasibility: Assessment | None
    previous_wire_fingerprints: tuple[str, ...]


def _premises(gap, evidence):
    texts = [gap.description, *(assertion.text for assertion in gap.assertions)]
    if analysis := gap.limitation_analysis:
        texts.extend([analysis.affected_inference, analysis.why_unresolved, *analysis.unsupported_assumptions])
    premises = {f"P{i}": text for i, text in enumerate(dict.fromkeys(texts), 1) if text.strip()}
    packed = {item.reference for item in evidence}
    assertion_refs = {}
    for assertion in gap.assertions:
        assertion_refs.setdefault(assertion.text, []).extend(ref for ref in assertion.evidence_refs if ref in packed)
    return premises, {key: list(dict.fromkeys(assertion_refs[text])) for key, text in premises.items() if assertion_refs.get(text)}


def _result_fingerprint(result, details=None, debate=None):
    data = result.model_dump(mode="json")
    if details is None:
        return _digest(data)
    fields = [data, details.model_dump(mode="json")]
    if debate is not None:
        fields.append(debate.model_dump(mode="json"))
    return _digest(fields)


def _assessment_fingerprint(input_key, evidence, coverage, config, feasibility_status, feasibility_id, feasibility_hash=None,
                            publications=None):
    legacy = config.version == "critic-retrieval-v1"
    stable_coverage = coverage.model_dump(mode="json", include=_LEGACY_COVERAGE_FIELDS if legacy else None,
                                          exclude={"searched_at", "stage_ms", "embedding_before", "embedding_after"})
    # Historical records predate the explicit readiness budget and omit it from their fingerprint.
    identity = [input_key, [item.model_dump(mode="json") for item in evidence],
                stable_coverage, config.model_dump(mode="json", exclude_none=True), feasibility_status, feasibility_id]
    if not legacy:
        identity.append(feasibility_hash)
    if publications is not None:
        identity.append(publications)
    return _digest(identity)


def _lease_active(prior):
    until = prior.get("lease_until")
    if not isinstance(until, datetime):
        return True
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return until > datetime.now(timezone.utc)


class CriticService:
    def __init__(self, database, settings, client=None, embedder=None, *, rebuttal_client=None):
        self.db, self.settings = database, settings
        self.repo = CriticRepository(database, settings)
        self.gaps = GapService(database, settings)
        self.feasibility = FeasibilityService(database, settings)
        self.transport = evaluator.provider_settings(settings)
        self._use_configured_transport = client is None
        self.client = client if client is not None else QwenClaimClient(self.transport)
        self.rebuttal_transport = rebuttal.provider_settings(settings)
        self.rebuttal_client = rebuttal_client
        self.embedder = embedder
        self.config = retrieval_config(settings)

    def _prepare(self, gap_id, mode, *, debate=False):
        try:
            gap = self.gaps.get(gap_id, mode)
            if gap is None:
                raise CriticNotFound("Candidate not found.")
            if not gap.current:
                raise EvidenceUnavailable("The selected candidate is not current.", "stale_evidence")
            original, qualifier_refs = self._original_evidence(gap)
            publications = self._publications(original)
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
        premises, premise_sources = _premises(gap, original)
        dependencies = [gap_id, mode, fingerprint, [item.model_dump(mode="json") for item in original],
                        premise_sources, qualifier_refs, publications, feasibility_key, self.config.model_dump(mode="json")]
        keys = tuple(_digest([*dependencies, identity]) for identity in evaluator.evaluator_fingerprints(self.transport))
        current_rebuttal, attributed, summary_rebuttal, contextual_rebuttal, original_rebuttal = rebuttal.fingerprints(self.rebuttal_transport)
        debate_key = _digest([keys[0], evaluator.DEBATE_SOURCE_GUIDANCE, current_rebuttal])
        earlier_debates = (_digest([keys[1], evaluator.DEBATE_SOURCE_GUIDANCE, attributed]),
                           _digest([keys[1], summary_rebuttal]), _digest([keys[1], contextual_rebuttal]),
                           _digest([keys[2], original_rebuttal]))
        keys = (debate_key, *keys, *earlier_debates) if debate else (*keys, debate_key, *earlier_debates)
        return CriticInput(gap, fingerprint, keys[0], premises, premise_sources, qualifier_refs, original, feasibility, keys[1:])

    def _original_evidence(self, gap):
        if gap.discovery_pathway == "comparison":
            selected, _, fingerprint = select_evidence(self.db, self.settings, gap.comparison_ids, gap.provenance_mode)
            sources = [source for comparison in selected["comparisons"] for source in comparison["sources"]]
            context = []
            qualifier_refs = {}
        else:
            selected, _, fingerprint = select_limitation_evidence(self.db, self.settings, gap.claim_refs, gap.provenance_mode)
            sources = selected["trusted_claims"]
            context = [EvidenceItem(origin="original", kind="source_context", **{
                key: value for key, value in source.items() if key != "evidence_type"
            }) for source in selected["source_passages"] if source["reference"] in gap.qualifying_refs]
            included = {item.reference for item in context}
            links = {(item["paper_id"], item["chunk_id"]): [ref for ref in item["passage_refs"] if ref in included]
                     for item in selected["contexts"]}
            qualifier_refs = {item["reference"]: links[(item["paper_id"], item["chunk_id"])]
                              for item in sources if links.get((item["paper_id"], item["chunk_id"]))}
        if fingerprint != gap.evidence_fingerprint:
            raise EvidenceUnavailable("The candidate source evidence changed.", "stale_evidence")
        items = [claim_evidence(self.db, source, reference=source["reference"], origin="original",
                                comparison_id=source.get("comparison_id")) for source in sources]
        if not items or any(item is None for item in items):
            raise EvidenceUnavailable("Original trusted evidence is unavailable or changed.", "stale_evidence")
        return items + context, qualifier_refs

    def _fresh_input(self, gap_id, mode):
        try:
            return self._prepare(gap_id, mode)
        except (EvidenceUnavailable, CriticNotFound):
            return None

    def _publications(self, evidence):
        try:
            return publication_groups(self.db, {item.paper_id for item in evidence if item.kind == "trusted_claim"})
        except (ClaimStorageError, PaperNotFoundError) as error:
            raise EvidenceUnavailable("Publication identity could not be verified.", "stale_evidence") from error

    def _current_publications(self, prepared, evidence):
        with timeout(self.config.timeout_seconds):
            current = self._fresh_input(prepared.gap.gap_id, prepared.gap.provenance_mode)
            if (current is None or prepared.fingerprint not in (current.fingerprint, *current.previous_wire_fingerprints)
                    or not evidence_current(self.db, [item for item in evidence if item.origin == "retrieved"],
                                            prepared.gap.provenance_mode)):
                raise EvidenceUnavailable("The critique dependencies changed.", "stale_evidence")
            return self._publications(evidence)

    def _retrieve_and_pack(self, prepared, *, debate=False):
        queries = focused_queries(prepared.gap, prepared.premises, self.config.max_queries)
        retrieved, coverage = retrieve(self.db, self.settings, self.config, prepared.gap.provenance_mode,
                                       queries, prepared.evidence, self.embedder)
        with stage_time(coverage, "context_assembly"), timeout(self.config.timeout_seconds):
            evidence = [*prepared.evidence, *retrieved]
            texts = shared_source_texts(self.db, evidence) if coverage.status != "failed" else {}
            publications = self._publications(evidence) if len({item.paper_id for item in evidence}) > 1 else []
            return bounded_payload(prepared, self.config, retrieved, coverage, transport=self.transport,
                                   source_texts=texts, publications=publications, debate=debate)

    def diagnose_retrieval(self, gap_id, mode, *, debate=False):
        """Read evidence and build the critic input without reserving or invoking a critic."""
        prepared = self._prepare(gap_id, mode)
        payload, evidence, coverage, feasibility = self._retrieve_and_pack(prepared, debate=debate)
        return {
            "gap_id": gap_id, "provenance_mode": mode, "retrieval_config": self.config.model_dump(mode="json"),
            "retrieval": coverage.model_dump(mode="json"),
            "context_fits": payload is not None, "feasibility_status": feasibility,
            "safe_token_budget": evaluator.safe_token_budget(self.transport),
            "request_preflight": evaluator.request_size(self.transport, payload)
            if payload is not None and coverage.status != "failed" else None,
            "selected_claims": [item.model_dump(mode="json", include={"reference", "paper_id", "claim_id",
                                                                      "chunk_id", "page_number"})
                                for item in evidence if item.origin == "retrieved"],
        }

    def _revision(self, prepared, prior):
        latest = self.repo.latest(prepared.fingerprint)
        if prior is None:
            return (latest["revision"], latest.get("reevaluated_from")) if latest else (0, None)

        if prior["status"] == "processing":
            if _lease_active(prior):
                raise WorkInProgress("This assessment is still being processed.")
            if prior["input_fingerprint"] == prepared.fingerprint:
                return prior["revision"], prior.get("reevaluated_from")

        prior_id = prior["assessment_id"]
        successor = self.repo.successor(prepared.fingerprint, prior_id)
        if successor is not None:
            return successor["revision"], prior_id
        if latest and latest["status"] == "processing" and _lease_active(latest):
            raise WorkInProgress("This input already has an assessment in progress.")
        return (latest["revision"] + 1 if latest else 0), prior_id

    def _generate_review(self, job, client, transport, payload, evidence, publications, diagnostics, *, second=False,
                         max_attempts=3):
        instructions, response_format = evaluator.request_contract(debate="publications" in payload)
        diagnostics.response_format = "json_object" if second else self.settings.critic_response_format
        json_mode = diagnostics.response_format == "json_object"
        qualifiers = {item["reference"]: item["qualifier_refs"] for item in payload["evidence"] if item.get("qualifier_refs")}
        resolved = None

        def validate(output):
            nonlocal resolved
            resolved = contract.resolve(output, evidence, qualifier_refs=qualifiers,
                                        publication_groups=publications, payload=payload)

        def record_validation(rule, field):
            diagnostics.failed_stage = "response_validation"
            if diagnostics.validation_rule is None:
                diagnostics.validation_rule = rule if rule in _VALIDATION_RULES else None
                diagnostics.output_field = field
            if diagnostics.structural_failure is None:
                diagnostics.structural_failure = {"truncated_response": "truncated",
                                                  "provider_json_validate_failed": "provider_schema",
                                                  "malformed_provider_response": "provider_envelope"}.get(rule)

        def record_contract(error):
            if isinstance(error, contract.CriticValidationError):
                record_validation(error.code, error.field_path)
                diagnostics.structural_failure = error.subtype
                diagnostics.violations = error.entries
                diagnostics.violation_count = error.count
                diagnostics.violations_truncated = error.count > len(error.entries)

        def record_attempt(usage):
            attempt = CriticAttempt.model_validate(usage)
            diagnostics.attempts.append(attempt)
            logger.info("Critic assessment=%s model=%s attempt=%d input_tokens=%s completion_tokens=%s reasoning_tokens=%s "
                        "total_tokens=%s estimated_input_tokens=%d reserved_completion_tokens=%d cumulative_provider_model_tokens=%s",
                        job["assessment_id"], transport.llm_model_name, len(diagnostics.attempts), attempt.input_tokens,
                        attempt.completion_tokens, attempt.reasoning_tokens, attempt.total_tokens,
                        attempt.estimated_input_tokens, attempt.reserved_completion_tokens, attempt.cumulative_provider_model_tokens)

        options = rebuttal.completion_options(transport) if second else {
            "max_completion_tokens": self.settings.critic_max_completion_tokens,
            "completion_token_field": self.settings.critic_completion_token_field,
        }
        structured(
            client, transport, CriticOutput, "gap_rebuttal" if second else "gap_critique",
            rebuttal.INSTRUCTIONS if second else instructions, payload, validate,
            assessment_timeout_seconds=transport.llm_timeout_seconds, max_assessment_attempts=max_attempts,
            assessment_name="devil's advocate assessment", json_mode=json_mode, compact_payload=True,
            response_format=response_format, on_validation_failure=record_validation,
            json_contract=evaluator.json_contract() if json_mode else None,
            parse_response=lambda raw: contract.parse_response(
                raw, response_format["json_schema"]["schema"], allow_output_wrapper=json_mode),
            on_contract_failure=record_contract, completion_options={**options, "on_attempt": record_attempt},
        )
        return resolved

    def _rebut(self, job, initial, pending, payload, evidence, publications):
        transport = self.rebuttal_transport
        diagnostics = pending.diagnostics
        stage = "context_assembly"
        try:
            packed, size, omitted = rebuttal.pack(transport, payload, initial)
            pending = pending.model_copy(update={"estimated_input_tokens": size["estimated_input_tokens"],
                                                 "omitted_retrieved_claims": omitted})
            if packed is None:
                diagnostics.failed_stage = stage
                diagnostics.token_headroom = size["safe_token_budget"]
                reason = ("rebuttal_token_budget" if size["estimated_total_tokens"] > size["safe_token_budget"]
                          else "rebuttal_context_budget")
                return initial, pending.model_copy(update={"failure_reason": reason})
            stage = "provider_configuration"
            if self.rebuttal_client is None:
                evaluator.validate_provider(transport)
            client = self.rebuttal_client if self.rebuttal_client is not None else QwenClaimClient(transport)
            stage = "provider_request"
            result, _ = self._generate_review(
                job, client, transport, packed, evidence,
                publications, diagnostics, second=True, max_attempts=1,
            )
            return result, pending.model_copy(update={"status": "completed", "initial_review": initial, "failure_reason": None})
        except ClaimExtractionError as error:
            diagnostics.failed_stage = diagnostics.failed_stage or stage
            if isinstance(error, LLMRateLimitError):
                diagnostics.rate_limit_origin = error.origin
                diagnostics.token_headroom = error.headroom
            return initial, pending.model_copy(update={"failure_reason": failure_reason(error)})
        except Exception as error:
            diagnostics.failed_stage = stage
            logger.error("Rebuttal failed assessment=%s error_type=%s", job["assessment_id"], type(error).__name__)
            return initial, pending.model_copy(update={"failure_reason": failure_reason(error)})

    def assess(self, gap_id, mode, reevaluate_from=None, *, debate=False):
        prior = self.repo.get(reevaluate_from, mode) if reevaluate_from else None
        if reevaluate_from and (not prior or prior["gap_id"] != gap_id):
            raise CriticNotFound("Prior assessment not found for this candidate.")
        prepared = self._prepare(gap_id, mode, debate=debate)
        revision, parent = self._revision(prepared, prior)

        fields = {
            "gap_id": gap_id, "provenance_mode": mode, "discovery_pathway": prepared.gap.discovery_pathway,
            "candidate_fingerprint": prepared.candidate_fingerprint, "reevaluated_from": parent,
            "model_name": self.transport.llm_model_name, "provider": quota_provider(self.transport.llm_api_url),
            "prompt_version": evaluator.PROMPT_VERSION, "original_premises": prepared.premises,
            "original_paper_ids": sorted({item.paper_id for item in prepared.evidence}),
            "retrieval_config": self.config.model_dump(mode="python"),
        }
        job, owner = self.repo.reserve(prepared.fingerprint, revision, fields, debate=debate)
        if not owner:
            return self.present(job, prepared), True
        if debate and job.get("debate_started"):
            # A crash can leave a provider dispatch ambiguous. Never redispatch that revision.
            saved = job.get("debate_checkpoint") or {"status": "failed", "failure_reason": "debate_interrupted"}
            return self.present(self.repo.finish(job, {**saved, "debate_checkpoint": None}), prepared), True

        values = {}
        diagnostics = CriticDiagnostics()
        stage = "provider_configuration"

        try:
            if self._use_configured_transport:
                evaluator.validate_provider(self.transport)
            stage = "retrieval"
            payload, evidence, coverage, feasibility_status = self._retrieve_and_pack(prepared, debate=debate)
            logger.info("Critic assessment=%s retrieval_stage=%s search_execution=%s queries=%d/%d "
                        "claims_considered=%s claims_included=%d timings_ms=%s limitations=%s omissions=%s",
                        job["assessment_id"], coverage.failed_stage, coverage.execution, coverage.queries_completed,
                        coverage.queries_planned, coverage.claims_considered, coverage.included_claims,
                        coverage.stage_ms, coverage.limitations, coverage.omissions)
            feasibility_id = prepared.feasibility.assessment_id if prepared.feasibility else None
            feasibility_hash = prepared.feasibility.result_fingerprint if prepared.feasibility else None
            values = {
                "evidence": [item.model_dump(mode="python") for item in evidence], "retrieval": coverage.model_dump(mode="python"),
                "assessment_fingerprint": _assessment_fingerprint(prepared.fingerprint, evidence, coverage, self.config,
                                                                  feasibility_status, feasibility_id, feasibility_hash),
                "feasibility_status": feasibility_status, "feasibility_assessment_id": feasibility_id,
                "feasibility_result_fingerprint": feasibility_hash,
            }
            if coverage.status == "failed":
                diagnostics.failed_stage = "retrieval"
                reason = "embedding_initialization_unavailable" if coverage.failed_stage == "initialization" else "retrieval_unavailable"
                values.update(status="unavailable", failure_reason=reason)
            elif payload is None:
                diagnostics.failed_stage = "context_assembly"
                reason = "critic_context_budget"
                if "critic_token_budget" in coverage.limitations:
                    reason = "critic_token_budget"
                    diagnostics.token_headroom = evaluator.safe_token_budget(self.transport)
                values.update(status="incomplete", failure_reason=reason)
            else:
                stage = "dependency_validation"
                publications = self._current_publications(prepared, evidence)
                if debate:
                    self.repo.checkpoint(job, {"debate_started": True})
                stage = "provider_request"
                result, details = self._generate_review(
                    job, self.client, self.transport, payload, evidence, publications, diagnostics,
                    max_attempts=1 if debate else 3,
                )
                stage = "dependency_validation"
                if self._current_publications(prepared, evidence) != publications:
                    raise EvidenceUnavailable("The critique publication identity changed.", "stale_evidence")
                values["assessment_fingerprint"] = _assessment_fingerprint(
                    prepared.fingerprint, evidence, coverage, self.config, feasibility_status,
                    feasibility_id, feasibility_hash, publications,
                )
                debate_record = None
                if debate:
                    transport = self.rebuttal_transport
                    pending = CriticDebate(
                        status="incomplete", model_name=transport.llm_model_name, provider=quota_provider(transport.llm_api_url),
                        reasoning_effort=transport.critic_rebuttal_reasoning_effort, failure_reason="rebuttal_interrupted",
                        reserved_completion_tokens=transport.critic_rebuttal_max_completion_tokens,
                    )
                    self.repo.checkpoint(job, {"debate_checkpoint": {
                        **values, "status": "completed", "failure_reason": None,
                        "result": result.model_dump(mode="json"), "contract_details": details.model_dump(mode="json"),
                        "debate": pending.model_dump(mode="python"), "diagnostics": diagnostics.model_dump(mode="python"),
                        "result_fingerprint": _result_fingerprint(result, details, pending),
                    }})
                    result, debate_record = self._rebut(job, result, pending, payload, evidence, publications)
                    if self._current_publications(prepared, evidence) != publications:
                        raise EvidenceUnavailable("The critique publication identity changed.", "stale_evidence")
                    values["debate"] = debate_record.model_dump(mode="python")
                values.update(status="completed", result=result.model_dump(mode="json"), failure_reason=None,
                              contract_details=details.model_dump(mode="json"),
                              result_fingerprint=_result_fingerprint(result, details, debate_record))
        except EvidenceUnavailable as error:
            diagnostics.failed_stage = stage
            values.update(status="stale", failure_reason=failure_reason(error))
        except ClaimExtractionError as error:
            unavailable = isinstance(error, (LLMConfigurationError, LLMProviderError))
            diagnostics.failed_stage = diagnostics.failed_stage or stage
            values.update(status="unavailable" if unavailable else "failed", failure_reason=failure_reason(error))
            if isinstance(error, LLMRateLimitError):
                diagnostics.rate_limit_origin = error.origin
                diagnostics.token_headroom = error.headroom
                if error.request_too_large:
                    values.update(status="incomplete", failure_reason="critic_token_budget")
                elif error.retry_after is not None:
                    values["retry_after_seconds"] = ceil(error.retry_after)
        except Exception as error:
            diagnostics.failed_stage = stage
            self.repo.finish(job, {**values, "status": "failed", "failure_reason": failure_reason(error),
                                   "diagnostics": diagnostics.model_dump(mode="python")})
            raise

        if debate:
            values["debate_checkpoint"] = None
        values["diagnostics"] = diagnostics.model_dump(mode="python")
        try:
            CriticAssessment.model_validate({**job, **values, "current": values["status"] == "completed"})
        except ValidationError as error:
            diagnostics.failed_stage = "persistence"
            self.repo.finish(job, {"status": "failed", "failure_reason": "internal_failure",
                                   "diagnostics": diagnostics.model_dump(mode="python")})
            raise ClaimStorageError("The critique could not be validated for storage.") from error
        logger.info("Critic assessment=%s status=%s stage=%s rule=%s field=%s mode=%s structural_failure=%s "
                    "attempts=%d rate_limit_origin=%s token_headroom=%s",
                    job["assessment_id"], values["status"], diagnostics.failed_stage, diagnostics.validation_rule,
                    diagnostics.output_field, diagnostics.response_format, diagnostics.structural_failure,
                    len(diagnostics.attempts), diagnostics.rate_limit_origin, diagnostics.token_headroom)
        return self.present(self.repo.finish(job, values)), False

    def _provenance_current(self, record, assessment):
        original = record.get("original_paper_ids")
        if original is None:
            raw = self.db.research_gaps.find_one({"gap_id": assessment.gap_id, "provenance_mode": assessment.provenance_mode})
            if raw is None:
                return False
            try:
                gap = GapRecord.model_validate(raw)
            except ValidationError:
                return False
            if candidate_fingerprint(gap) != assessment.candidate_fingerprint:
                return False
            original = [*gap.paper_ids, *(item.paper_id for item in gap.evidence),
                        *(item.paper_id for item in (gap.claim_refs or []))]
        if not original or any(not isinstance(paper, str) or not paper for paper in original):
            return False
        papers = set(original) | {item.paper_id for item in assessment.evidence}
        eligible = self.db.papers.distinct("paper_id", {"paper_id": {"$in": list(papers)},
                                                       "provenance": assessment.provenance_mode})
        return papers == set(eligible)

    def present(self, record, prepared=_UNLOADED):
        try:
            assessment = CriticAssessment.model_validate({**record, "current": record["status"] == "completed"})
        except (ValidationError, KeyError) as error:
            raise ClaimStorageError("The stored critique is invalid.") from error
        if not self._provenance_current(record, assessment):
            redacted = {"result": None, "debate": None, "contract_details": None, "evidence": [], "original_premises": {}}
            if assessment.retrieval is not None:
                redacted["retrieval"] = assessment.retrieval.model_copy(update={"eligible_claims_by_paper": {},
                                                                              "selected_claims_by_paper": {}})
            if assessment.current:
                redacted.update(status="stale", current=False, failure_reason="source_provenance_changed")
            return assessment.model_copy(update=redacted)
        if not assessment.current:
            return assessment
        publications = (assessment.contract_details.publication_groups
                        if isinstance(assessment.contract_details, (CriticReviewDetails, CriticV4Details)) else None)
        if (record.get("result_fingerprint") != _result_fingerprint(assessment.result, assessment.contract_details, assessment.debate)
            or assessment.assessment_fingerprint != _assessment_fingerprint(
                record["input_fingerprint"], assessment.evidence, assessment.retrieval, assessment.retrieval_config,
                assessment.feasibility_status, assessment.feasibility_assessment_id,
                assessment.feasibility_result_fingerprint, publications)):
            return assessment.model_copy(update={"status": "stale", "current": False, "result": None, "debate": None, "contract_details": None,
                                                 "evidence": [], "failure_reason": "invalid_stored_result"})
        if prepared is _UNLOADED:
            prepared = self._fresh_input(assessment.gap_id, assessment.provenance_mode)
        if self.repo.has_newer_completed(record):
            return assessment.model_copy(update={"status": "stale", "current": False,
                                                 "failure_reason": "superseded_assessment"})
        if (prepared is not None and record["input_fingerprint"] in (prepared.fingerprint, *prepared.previous_wire_fingerprints)
            and prepared.premises == assessment.original_premises
            and evidence_current(self.db, [item for item in assessment.evidence if item.origin == "retrieved"],
                                 assessment.provenance_mode)):
            try:
                if publications is None or publications == self._publications(assessment.evidence):
                    return assessment
            except EvidenceUnavailable:
                pass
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
