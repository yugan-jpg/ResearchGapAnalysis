"""Run bounded, checkpointed analysis in one application worker."""

from datetime import datetime, timedelta, timezone
from copy import deepcopy
from itertools import combinations
import logging
from math import ceil
from threading import Lock
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import PyMongoError

from app.modules.devils_advocate.service import CriticService
from app.modules.feasibility_checker.service import FeasibilityService
from app.modules.pipeline.stages import PipelineStages, stage_failure
from app.modules.research_gap_analysis.service import GapService
from app.modules.research_gap_ranking.service import rank_gaps
from app.schemas.pipeline import AnalysisCandidate, AnalysisProgress, AnalysisResults, AnalysisStart, AnalysisUnit, STAGES

logger = logging.getLogger(__name__)
_worker = Lock()
_kind = "phase9_pipeline"
_steps_per_pass = 10
_lease_duration = timedelta(minutes=30)
_candidate_limit = 12
_optional_stages = {"feasibility", "devils_advocate"}
_assessment_quota_wait_limit = 120
_assessment_recovery_cooldown = timedelta(minutes=1)


class AnalysisNotFound(ValueError):
    pass


class AnalysisConflict(ValueError):
    def __init__(self, reason, retry_after_seconds=None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _ids(units, field):
    return list(dict.fromkeys(
        value for unit in units for value in unit["details"].get(field, []) if isinstance(value, str)
    ))


def _stage_status(units):
    states = {unit["status"] for unit in units}
    if not states:
        return "skipped"
    if len(states) == 1:
        return next(iter(states))
    if states & {"failed", "partial", "deferred"}:
        return "partial"
    return "completed" if "completed" in states else "empty"


def _short_quota_wait(seconds):
    return seconds is not None and 0 <= seconds <= _assessment_quota_wait_limit


def _assessment_recovery_units(row):
    legacy = not row.get("assessment_recovery_initialized")
    recoverable = []
    for stage in row["stages"]:
        if stage["stage"] not in _optional_stages:
            continue
        for unit in stage["units"]:
            state = unit["status"], unit.get("reason")
            if unit["details"].get("assessment_recovery_attempted"):
                continue
            quota = unit["status"] == "failed" and unit.get("reason") in {"rate_limited", "assessment_quota_retry_exhausted"}
            legacy_case = legacy and (state == ("skipped", "earlier_quota_limit") or
                (stage["stage"] == "feasibility" and state == ("failed", "provider_json_validate_failed")))
            if quota or legacy_case:
                recoverable.append((stage, unit))
    return recoverable


def _assessment_recovery_wait(row):
    if not row.get("assessment_recovery_initialized"):
        return 0
    requested = max((unit.get("retry_after_seconds") or 0 for _, unit in _assessment_recovery_units(row)), default=0)
    wait = max(_assessment_recovery_cooldown, timedelta(seconds=requested))
    return max(0, ceil((_utc(row["updated_at"]) + wait - _now()).total_seconds()))


class PipelineService:
    def __init__(self, database, settings, stages=None):
        self.db, self.settings = database, settings
        self.runs = database.analysis_runs
        self.adapters = stages if stages is not None else PipelineStages(database, settings)

    def _papers(self, request):
        papers = list(self.db.papers.find({"paper_id": {"$in": request.paper_ids}},
                                         {"_id": 0, "paper_id": 1, "provenance": 1, "status": 1}))
        if {paper["paper_id"] for paper in papers} != set(request.paper_ids):
            return "paper_not_found"
        if any(paper.get("status") != "processed" for paper in papers):
            return "paper_not_ready"
        modes = {paper.get("provenance") or "unknown" for paper in papers}
        if modes - {request.provenance_mode, "unknown"}:
            return "provenance_mismatch"
        if "unknown" in modes:
            return "provenance_review_required"
        return None

    def create(self, request: AnalysisStart, *, uploaded=False):
        reason = self._papers(request)
        if reason == "paper_not_found":
            raise AnalysisNotFound(reason)
        if reason and not (uploaded and reason == "provenance_review_required"):
            raise AnalysisConflict(reason)
        key = "analysis:" + uuid4().hex
        now = _now()
        row = {
            "_id": key, "kind": _kind, "request": request.model_dump(mode="json"),
            "status": "awaiting_provenance" if reason else "queued", "reason": reason, "active_stage": None,
            "stages": [{"stage": name, "status": "pending", "units": []} for name in STAGES],
            "created_at": now, "updated_at": now, "assessment_recovery_initialized": True,
        }
        self.runs.insert_one(row)
        return self._progress(row)

    def _get(self, run_id):
        row = self.runs.find_one({"_id": run_id, "kind": _kind})
        if row is None:
            raise AnalysisNotFound(run_id)
        return row

    def _progress(self, row):
        status, reason = row["status"], row.get("reason")
        seconds = None
        if status == "running" and _utc(row["lease_until"]) <= _now():
            status, reason = "paused", "worker_interrupted"
        if row.get("retry_at"):
            seconds = max(0, ceil((_utc(row["retry_at"]) - _now()).total_seconds()))
        request = AnalysisStart.model_validate(row["request"])
        reopen_assessments = status == "partial" and bool(_assessment_recovery_units(row))
        if reopen_assessments:
            seconds = max(seconds or 0, _assessment_recovery_wait(row)) or None
        can_continue = ((status in {"queued", "paused"} or reopen_assessments) and not seconds
                        or status == "awaiting_provenance" and self._papers(request) is None)
        return AnalysisProgress(run_id=row["_id"], request=request, status=status,
                                active_stage=row["active_stage"], stages=row["stages"], reason=reason,
                                can_continue=can_continue, retry_after_seconds=seconds,
                                created_at=row["created_at"], updated_at=row["updated_at"])

    def progress(self, run_id):
        return self._progress(self._get(run_id))

    def continuation(self, run_id):
        progress = self.progress(run_id)
        if progress.retry_after_seconds:
            raise AnalysisConflict("rate_limited", progress.retry_after_seconds)
        if progress.status == "awaiting_provenance" and not progress.can_continue:
            raise AnalysisConflict(self._papers(progress.request) or "provenance_review_required")
        if not progress.can_continue:
            raise AnalysisConflict("analysis_already_running" if progress.status == "running" else "analysis_finished")
        if reason := self._papers(progress.request):
            raise AnalysisConflict(reason)
        return progress

    def apply_critic_assessment(self, run_id, assessment_id):
        """Attach a current standalone revision to its saved failed pipeline checkpoint."""
        row = self._get(run_id)
        request = AnalysisStart.model_validate(row["request"])
        if reason := self._papers(request):
            raise AnalysisConflict(reason)
        critic = CriticService(self.db, self.settings)
        record = critic.repo.get(assessment_id, request.provenance_mode)
        if not record or record["status"] != "completed":
            raise AnalysisConflict("critic_assessment_unavailable")
        stage = next(item for item in row["stages"] if item["stage"] == "devils_advocate")
        unit = next((item for item in stage["units"] if item["key"] == record["gap_id"]), None)
        if not unit:
            raise AnalysisConflict("critic_checkpoint_mismatch")
        prior_id = unit["details"].get("assessment_id")
        if unit["status"] == "completed" and prior_id == assessment_id:
            return self._progress(row)
        if row["status"] != "partial" or unit["status"] != "failed" or not prior_id or not record.get("reevaluated_from"):
            raise AnalysisConflict("critic_checkpoint_mismatch")
        assessment = critic.present(record)
        if not assessment.current or assessment.result is None:
            raise AnalysisConflict("critic_assessment_unavailable")

        previous_stages = deepcopy(row["stages"])
        unit.update(status="completed", reason=None, retry_after_seconds=None,
                    details={"assessment_id": assessment_id, "assessment_status": "completed", "reused": True})
        stage["status"] = _stage_status(stage["units"])
        partial = any(item["status"] in {"partial", "failed"} for item in row["stages"])
        result = self.runs.find_one_and_update(
            {"_id": run_id, "kind": _kind, "status": "partial", "updated_at": row["updated_at"],
             "stages": previous_stages},
            {"$set": {"stages": row["stages"], "status": "partial" if partial else "completed",
                      "reason": "some_stages_incomplete" if partial else None, "updated_at": _now()}},
            return_document=ReturnDocument.AFTER,
        )
        if result is None:
            raise AnalysisConflict("critic_checkpoint_changed")
        return self._progress(result)

    def _claim(self, run_id):
        now = _now()
        claimable = [{"status": {"$in": ["queued", "paused", "awaiting_provenance"]}},
                     {"status": "running", "lease_until": {"$lte": now}}]
        lease = {"status": "running", "lease_id": uuid4().hex, "lease_until": now + _lease_duration,
                 "updated_at": now, "reason": None}
        row = self.runs.find_one_and_update(
            {"_id": run_id, "kind": _kind, "$and": [
                {"$or": claimable},
                {"$or": [{"retry_at": None}, {"retry_at": {"$lte": now}}]},
            ]},
            {"$set": lease, "$unset": {"retry_at": ""}},
            return_document=ReturnDocument.AFTER,
        )
        if row is not None:
            return row
        partial = self.runs.find_one({"_id": run_id, "kind": _kind, "status": "partial"})
        if partial is None or _assessment_recovery_wait(partial):
            return None
        recoverable = _assessment_recovery_units(partial)
        if not recoverable:
            return None
        for stage, unit in recoverable:
            stage["status"] = unit["status"] = "deferred"
            unit["details"]["assessment_recovery_attempted"] = True
        ranking = next(stage for stage in partial["stages"] if stage["stage"] == "ranking")
        ranking.update(status="pending", units=[])
        return self.runs.find_one_and_update(
            {"_id": run_id, "kind": _kind, "status": "partial", "updated_at": partial["updated_at"]},
            {"$set": {**lease, "stages": partial["stages"], "assessment_recovery_initialized": True},
             "$unset": {"retry_at": ""}},
            return_document=ReturnDocument.AFTER,
        )

    def _save(self, row, *, status="running", reason=None, retry_after_seconds=None):
        now = _now()
        fields = {"stages": row["stages"], "active_stage": row["active_stage"], "status": status,
                  "reason": reason, "updated_at": now, "assessment_recovery_initialized": True}
        update = {"$set": fields}
        if status == "running":
            fields["lease_until"] = now + _lease_duration
        else:
            update["$unset"] = {"lease_id": "", "lease_until": ""}
            if retry_after_seconds:
                fields["retry_at"] = now + timedelta(seconds=retry_after_seconds)
        result = self.runs.update_one({"_id": row["_id"], "kind": _kind, "status": "running",
                                       "lease_id": row["lease_id"]}, update)
        return result.matched_count == 1

    def _tasks(self, stage, request, collected):
        papers, mode = request.paper_ids, request.provenance_mode
        adapters = self.adapters
        ready = [unit["key"] for unit in collected["claim_extraction"] if unit["status"] in {"completed", "partial"}]
        if stage == "ingestion":
            return [("papers", adapters.ingest, (papers, mode))]
        if stage == "embeddings":
            return [(paper, adapters.embed, (paper, mode, 64)) for paper in papers]
        if stage == "claim_extraction":
            return [(paper, adapters.extract, (paper, mode, request.max_chunks_per_paper, 8)) for paper in papers]
        if stage == "structural_similarity":
            return [
                (f"{index}-{direction}", adapters.discover, (left, right, mode, request.max_comparisons))
                for index, (a, b) in enumerate(combinations(ready, 2))
                for direction, (left, right) in enumerate(((a, b), (b, a)))
            ]
        if stage == "contradiction_detection":
            discovery = collected["structural_similarity"]
            ids = list(dict.fromkeys([*_ids(discovery, "queued_comparison_ids"),
                                      *_ids(discovery, "comparison_ids")]))[:request.max_comparisons]
            return [(comparison, adapters.detect, ([comparison], mode)) for comparison in ids]
        if stage == "gap_generation":
            ids = _ids(collected["contradiction_detection"], "eligible_comparison_ids")[:request.max_comparisons]
            return [(comparison, adapters.generate_comparison, ([comparison], mode)) for comparison in ids] + [
                (paper, adapters.generate_limitation, (paper, mode, 3)) for paper in ready
            ]
        gaps = _ids(collected["gap_generation"], "gap_ids")[:request.max_assessments]
        if stage == "feasibility":
            return [(gap, adapters.feasibility, (gap, mode)) for gap in gaps]
        if stage == "devils_advocate":
            return [(gap, adapters.critic, (gap, mode)) for gap in gaps] if request.include_critic else []
        return []

    def _work(self, key, call, args, stage, previous):
        retry_failed = (previous and previous["reason"] in {"rate_limited", "provider_timeout", "provider_unavailable"}
                        and stage in {"claim_extraction", "contradiction_detection"})
        options = {"retry_failed": True} if retry_failed else {}
        recovery = previous and previous["details"].get("assessment_recovery_attempted", False)
        quota_retry = previous and (previous["reason"] == "rate_limited" or recovery)
        if stage == "devils_advocate" and quota_retry and (prior := previous["details"].get("assessment_id")):
            options["reevaluate_from"] = prior
        try:
            result = call(*args, **options)
        except Exception as error:
            result = stage_failure(error)
            logger.warning("Phase 9 stage=%s reason=%s error_type=%s", stage, result.reason, type(error).__name__)
        deferred = result.needs_resume
        reason, seconds = result.reason, result.retry_after_seconds
        if stage in _optional_stages:
            deferred = reason == "rate_limited" and _short_quota_wait(seconds) and not quota_retry
            if deferred:
                seconds = max(1, seconds)
            else:
                if reason == "rate_limited" and quota_retry:
                    reason = "assessment_quota_retry_exhausted"
                if reason not in {"rate_limited", "assessment_quota_retry_exhausted"}:
                    seconds = None
        details = {**result.details, "assessment_recovery_attempted": True} if recovery else result.details
        return AnalysisUnit(key=key, status="deferred" if deferred else result.status,
                            reason=reason, details=details, retry_after_seconds=seconds)

    def execute(self, run_id):
        """Called by the API background task. One bounded pass per explicit request."""
        if not _worker.acquire(blocking=False):
            self.runs.update_one({"_id": run_id, "kind": _kind, "status": "queued"},
                                 {"$set": {"status": "paused", "reason": "worker_busy", "updated_at": _now()}})
            return
        try:
            if (row := self._claim(run_id)) is not None:
                self._execute(row)
        except PyMongoError as error:
            logger.warning("Phase 9 checkpoint unavailable error_type=%s", type(error).__name__)
        finally:
            _worker.release()

    def _execute(self, row):
        request = AnalysisStart.model_validate(row["request"])
        collected = {item["stage"]: item["units"] for item in row["stages"]}
        used = 0
        for stage, snapshot in zip(STAGES, row["stages"], strict=True):
            units = snapshot["units"]
            if snapshot["status"] in {"completed", "partial", "failed", "skipped", "empty"}:
                continue
            row["active_stage"] = stage
            if reason := self._papers(request):
                status = "awaiting_provenance" if reason == "provenance_review_required" else "failed"
                self._save(row, status=status, reason=reason)
                return
            if stage == "ranking":
                count = len(self._candidates(row, request))
                units.append(AnalysisUnit(key="ranking", status="completed" if count else "empty",
                                          details={"ranked_count": count}).model_dump(mode="json"))
            tasks = self._tasks(stage, request, collected)
            for key, call, args in tasks:
                existing = next((item for item in units if item["key"] == key), None)
                if existing and existing["status"] != "deferred":
                    continue
                if used >= _steps_per_pass:
                    snapshot["status"] = "deferred"
                    self._save(row, status="paused", reason="pass_limit")
                    return
                snapshot["status"] = "running"
                if not self._save(row):
                    return
                outcome = self._work(key, call, args, stage, existing)
                used += 1
                if existing:
                    units.remove(existing)
                units.append(outcome.model_dump(mode="json"))
                if outcome.status == "deferred":
                    snapshot["status"] = "deferred"
                    self._save(row, status="paused", reason=outcome.reason or "additional_work",
                               retry_after_seconds=outcome.retry_after_seconds)
                    return
                if stage == "ingestion" and outcome.status == "failed":
                    snapshot["status"] = "failed"
                    self._save(row, status="failed", reason=outcome.reason or "ingestion_failed")
                    return
                if not self._save(row):
                    return
            snapshot["status"] = _stage_status(units)
            if not self._save(row):
                return
        row["active_stage"] = None
        partial = any(item["status"] in {"partial", "failed"} for item in row["stages"])
        self._save(row, status="partial" if partial else "completed",
                   reason="some_stages_incomplete" if partial else None)

    def _candidates(self, row, request):
        if self._papers(request):
            return []
        stages = {item["stage"]: item["units"] for item in row["stages"]}
        mode = request.provenance_mode
        gap_service = GapService(self.db, self.settings)
        feasibility_service = FeasibilityService(self.db, self.settings)
        critic_service = CriticService(self.db, self.settings)
        feasibility_units = {item["key"]: item for item in stages["feasibility"]}
        critic_units = {item["key"]: item for item in stages["devils_advocate"]}
        gaps, feasibility, critics = {}, {}, {}
        for gap_id in _ids(stages["gap_generation"], "gap_ids")[:_candidate_limit]:
            gap = gap_service.get(gap_id, mode)
            if not gap or not gap.current or set(gap.paper_ids) - set(request.paper_ids):
                continue
            gaps[gap_id] = gap
            if assessment_id := feasibility_units.get(gap_id, {}).get("details", {}).get("assessment_id"):
                record = self.db.feasibility_assessments.find_one(
                    {"_id": assessment_id, "gap_id": gap_id, "provenance_mode": mode})
                if record:
                    assessment = feasibility_service.present(record)
                    if assessment.current:
                        feasibility[gap_id] = assessment
            if assessment_id := critic_units.get(gap_id, {}).get("details", {}).get("assessment_id"):
                record = critic_service.repo.get(assessment_id, mode)
                if record and record["gap_id"] == gap_id:
                    assessment = critic_service.present(record)
                    if assessment.current or assessment.result is None:
                        critics[gap_id] = assessment
        ranked = rank_gaps(list(gaps.values()), provenance_mode=mode, feasibility=feasibility, critics=critics)
        return [
            AnalysisCandidate(gap=gaps[item.gap_id], ranking=item, feasibility=feasibility.get(item.gap_id),
                              feasibility_outcome=feasibility_units.get(item.gap_id), critic=critics.get(item.gap_id),
                              critic_outcome=critic_units.get(item.gap_id))
            for item in ranked
        ]

    def results(self, run_id):
        row = self._get(run_id)
        progress = self._progress(row)
        candidates = self._candidates(row, progress.request)
        generated = next(item["units"] for item in row["stages"] if item["stage"] == "gap_generation")
        warnings = ["Scores prioritize candidates for review within the selected evidence and bounded search."]
        if progress.status != "completed":
            warnings.append("This run has pending or incomplete stages.")
        if progress.request.question:
            warnings.append("The supplied question is a run label. Evidence selection and scoring use the selected papers.")
        if len(candidates) < len(_ids(generated, "gap_ids")):
            warnings.append("Some candidates exceeded the display limit or no longer have current eligible evidence.")
        return AnalysisResults(run=progress, candidates=candidates, warnings=warnings)
