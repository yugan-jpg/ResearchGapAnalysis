"""Bounded Phase 9 adapters over the existing scientific services."""

from dataclasses import dataclass, field
from math import ceil
from typing import Literal

from app.modules.claim_extraction.errors import ClaimExtractionError, ClaimStorageError, LLMRateLimitError, PaperNotFoundError
from app.modules.claim_extraction.groq_verifier import GroqClaimVerifier
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.claim_extraction.repository import ClaimRepository
from app.modules.claim_extraction.selection import same_publication, trusted_claims
from app.modules.claim_extraction.service import ClaimExtractionService
from app.modules.contradiction_detection.evaluator import PairEvaluator
from app.modules.contradiction_detection.repository import ComparisonRepository, candidate_id
from app.modules.contradiction_detection.service import ComparisonService
from app.modules.devils_advocate.service import CriticService
from app.modules.embeddings.backfill import EmbeddingBackfillService
from app.modules.embeddings.errors import EmbeddingError
from app.modules.embeddings.repository import EmbeddingRepository
from app.modules.embeddings.service import get_embedding_service
from app.modules.feasibility_checker.service import FeasibilityService
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable, comparison_gap_bases
from app.modules.research_gap_analysis.jobs import WorkInProgress, failure_reason
from app.modules.research_gap_analysis.limitation import ANCHOR_CATEGORIES
from app.modules.research_gap_analysis.service import GapService
from app.modules.structural_similarity.service import StructuralSimilarityService
from app.schemas.claims import ClaimExtractionFailure
from app.schemas.comparisons import DetectionRequest
from app.schemas.research_gaps import MAX_LIMITATION_CLAIMS, ClaimReference


@dataclass(frozen=True)
class StageResult:
    status: Literal["completed", "partial", "failed", "skipped", "empty"]
    details: dict = field(default_factory=dict)
    reason: str | None = None
    retry_after_seconds: int | None = None
    needs_resume: bool = False


def stage_failure(error):
    """Map service errors without exposing provider bodies or driver messages."""
    if isinstance(error, WorkInProgress):
        return StageResult("partial", reason="work_in_progress", needs_resume=True)
    if isinstance(error, EvidenceUnavailable):
        return StageResult("failed", reason=error.reason)
    if isinstance(error, LLMRateLimitError):
        retry_after = ceil(error.retry_after) if error.retry_after is not None else None
        return StageResult("failed", reason="rate_limited", retry_after_seconds=retry_after, needs_resume=True)
    if isinstance(error, ClaimStorageError):
        return StageResult("failed", reason="storage_unavailable", needs_resume=True)
    if isinstance(error, PaperNotFoundError):
        return StageResult("failed", reason="paper_unavailable")
    if isinstance(error, EmbeddingError):
        return StageResult("failed", reason="embedding_unavailable", needs_resume=True)
    reason = failure_reason(error)
    return StageResult("failed", reason=reason, needs_resume=reason in {"provider_timeout", "provider_unavailable",
                                                                        "storage_unavailable"})


def _verification_failure(claims):
    reasons = {claim.verification_failure_reason for claim in claims if claim.verification_status == "unavailable"}
    return StageResult("failed", reason="rate_limited" if "rate_limited" in reasons else "verification_unavailable",
                       needs_resume=True)


class PipelineStages:
    def __init__(self, database, settings, embedder=None):
        self.db = database
        self.settings = settings
        self.embedder = embedder if embedder is not None else get_embedding_service()
        self.comparisons = ComparisonRepository(database, settings)
        self.gaps = GapService(database, settings)

    def _admit(self, paper_id, mode):
        if mode not in {"genuine", "synthetic"}:
            raise EvidenceUnavailable("Invalid pipeline provenance mode.", "paper_unavailable")
        paper = self.db.papers.find_one(
            {"paper_id": paper_id, "provenance": mode, "status": "processed"},
            {"_id": 0, "paper_id": 1, "total_chunks": 1},
        )
        if paper is None:
            raise EvidenceUnavailable("A selected paper is unavailable or has ineligible provenance.", "paper_unavailable")
        return paper

    def ingest(self, paper_ids, mode):
        """Admit already ingested PDFs, including results from the upload route."""
        papers = [self._admit(paper_id, mode) for paper_id in paper_ids]
        return StageResult("completed", {"paper_ids": [paper["paper_id"] for paper in papers],
                                        "total_chunks": sum(paper.get("total_chunks", 0) for paper in papers)})

    def embed(self, paper_id, mode, limit):
        self._admit(paper_id, mode)
        outcome = EmbeddingBackfillService(EmbeddingRepository(self.db), self.embedder).backfill(paper_id, limit)
        details = {"paper_id": paper_id, "candidate_chunks": outcome.candidate_chunks,
                   "embedded_chunks": outcome.embedded_chunks, "remaining_chunks": outcome.remaining_chunks}
        if outcome.remaining_chunks:
            return StageResult("partial", details, "embedding_budget_reached")
        return StageResult("completed", details)

    def _trusted(self, paper_id, mode, *, limit=200, **filters):
        rows, _, _ = trusted_claims(self.db, paper_id=paper_id, limit=limit, provenance_mode=mode, **filters)
        return rows

    def extract(self, paper_id, mode, max_chunks, verification_limit, retry_failed=False):
        self._admit(paper_id, mode)
        settings = self.settings
        repository = ClaimRepository(self.db, embedder=self.embedder if settings.verifier_enabled else None)
        service = ClaimExtractionService(repository, QwenClaimClient(settings), settings.llm_model_name,
                                         GroqClaimVerifier(settings))
        details = {"paper_id": paper_id, "processed_chunks": 0, "new_verified_claims": 0, "legacy_claims_checked": 0}
        failure = None
        if (not settings.verifier_enabled or not settings.verifier_model_name
                or settings.verifier_model_name == settings.llm_model_name):
            failure = StageResult("failed", reason="verifier_configuration")
        else:
            try:
                if max_chunks:
                    selected = repository.representative_chunk_ids(paper_id, max_chunks, retry_failed)
                    outcome = service.extract(paper_id, max_chunks, retry_failed=retry_failed, chunk_ids=selected)
                    details.update(processed_chunks=outcome.processed_chunks, generated_claims=outcome.generated_claims,
                                   stored_claims=outcome.stored_claims, new_verified_claims=outcome.verification_accepted,
                                   failed_chunks=[ClaimExtractionFailure.model_validate(row).model_dump(
                                       mode="json", exclude_none=True) for row in outcome.failed_chunks])
                    if outcome.failed_chunks:
                        reason = outcome.failed_chunks[-1]["reason"]
                        failure = StageResult("failed", reason=reason,
                                              needs_resume=reason in {"rate_limited", "provider_unavailable", "provider_timeout"})
                    elif outcome.verification_unavailable:
                        failure = _verification_failure(outcome.claims)
                # New claims are verified by extract(). Revisit older pending work only after a healthy verifier run.
                if failure is None and verification_limit:
                    self._admit(paper_id, mode)
                    legacy = service.verify_existing(paper_id, verification_limit)
                    details.update(legacy_claims_checked=legacy.processed_claims,
                                   legacy_claims_verified=legacy.accepted_claims)
                    if legacy.unavailable_claims:
                        failure = _verification_failure(legacy.claims)
            except ClaimExtractionError as error:
                failure = stage_failure(error)
                if error.chunk_failure:
                    details["failed_chunks"] = [ClaimExtractionFailure.model_validate(
                        error.chunk_failure).model_dump(mode="json", exclude_none=True)]
        remaining = repository.count_remaining_chunks(paper_id, settings.llm_model_name)
        trusted_count = len(self._trusted(paper_id, mode))
        details.update(remaining_chunks=remaining, trusted_claim_sample_count=trusted_count)
        if failure is not None:
            return StageResult("partial" if trusted_count else "failed", details, failure.reason,
                               failure.retry_after_seconds, failure.needs_resume or bool(remaining and not trusted_count))
        if remaining:
            return StageResult("partial", details, "extraction_budget_reached", needs_resume=not trusted_count)
        if not trusted_count:
            return StageResult("empty", details, "no_trusted_claims")
        details["reused"] = details["processed_chunks"] == details["legacy_claims_checked"] == 0
        return StageResult("completed", details)

    @staticmethod
    def _pair_matches(record, paper_ids):
        return len(set(paper_ids)) == len(paper_ids) == 2 and {record[side]["paper_id"] for side in ("left", "right")} == set(paper_ids)

    def discover(self, source, target, mode, limit):
        self._admit(source, mode)
        self._admit(target, mode)
        if same_publication(self.db, source, target):
            return StageResult("skipped", {"comparison_ids": []}, "same_publication")
        paper_ids = sorted([source, target])
        existing = list(self.comparisons.collection.find({
            "paper_ids": paper_ids,
            "$or": [{"processing_status": {"$in": ["pending", "processing"]}}, {"verification_status": "verified"}],
        }).sort([("similarity_score", -1), ("comparison_id", 1)]).limit(self.settings.comparison_discovery_limit + limit))
        existing = [row for row in existing if self._pair_matches(row, paper_ids)]
        verified = self.comparisons.eligible_comparisons(
            provenance_mode=mode, comparison_ids=[row["comparison_id"] for row in existing], limit=max(1, len(existing)),
        )
        reusable = {row["comparison_id"] for row in verified}
        cached = [row["comparison_id"] for row in existing if row["comparison_id"] in reusable
                  or (row["processing_status"] in {"pending", "processing"} and self.comparisons.sources_current(row))]

        finder = StructuralSimilarityService(self.db, self.embedder, self.settings)
        candidates = {}
        scan_error = None
        cursor = None
        scanned = 0
        # Spend bounded extra pages when the first shortlist contains only already evaluated pairs.
        for _ in range(limit):
            try:
                pairs, cursor, page_scanned = finder.discover(
                    source, target, cursor, self.settings.comparison_discovery_limit,
                    self.settings.comparison_min_similarity, mode,
                )
            except EmbeddingError as error:
                if not (cached or candidates):
                    raise
                scan_error = stage_failure(error).reason
                break
            scanned += page_scanned
            pairs_by_id = {candidate_id(pair): pair for pair in pairs}
            known = self.comparisons.collection.find(
                {"_id": {"$in": list(pairs_by_id)}, "processing_status": {"$in": ["completed", "failed"]}},
            )
            for row in known:
                # Review-only or failed comparisons need explicit reconsideration.
                # Keep the existing refresh path for a verified but stale comparison.
                if (row["verification_status"] != "verified" or row["_id"] in reusable
                        or self.comparisons.sources_current(row)):
                    pairs_by_id.pop(row["_id"])
            candidates.update(pairs_by_id)
            if cursor is None or len(candidates) >= limit:
                break

        self._admit(source, mode)
        self._admit(target, mode)
        discovered, queued = [], []
        ranked = sorted(candidates.values(), key=lambda pair: (-pair.similarity_score, pair.left.claim_id, pair.right.claim_id))
        for pair in ranked[:limit]:
            record, changed = self.comparisons.enqueue(pair, self.settings)
            if (record["processing_status"] == "completed" and record["verification_status"] == "verified"
                    and not self.comparisons.sources_current(record)):
                record = self.comparisons.queue_reevaluation(record["comparison_id"])
                changed = True
            if record["processing_status"] in {"pending", "processing"}:
                discovered.append(record["comparison_id"])
            if changed:
                queued.append(record["comparison_id"])
        ids = list(dict.fromkeys([*discovered, *cached]))[:limit]
        details = {"comparison_ids": ids, "scanned": scanned, "source_scan_truncated": cursor is not None,
                   "queued": len(queued), "queued_comparison_ids": queued, "next_cursor": cursor,
                   "reused": not queued and bool(ids)}
        if scan_error:
            return StageResult("partial", details, scan_error)
        return StageResult("completed" if ids else "empty", details, None if ids else "no_comparison_candidates")

    def detect(self, ids, mode, retry_failed=False):
        if not ids:
            return StageResult("empty", {"comparison_ids": [], "eligible_comparison_ids": []}, "no_comparison_candidates")
        service = ComparisonService(self.comparisons, PairEvaluator(self.settings), self.settings)
        attempted = 0
        reason = None
        checked_ids = []
        for comparison_id in ids:
            row = self.comparisons.collection.find_one({"comparison_id": comparison_id})
            if row is None or not self._pair_matches(row, row["paper_ids"]):
                continue
            paper_id, other_paper_id = row["paper_ids"]
            self._admit(paper_id, mode)
            self._admit(other_paper_id, mode)
            checked_ids.append(comparison_id)
            if row["processing_status"] == "completed":
                continue
            if row["processing_status"] == "failed" and not retry_failed:
                reason = row.get("failure_reason") or "comparison_failed"
                continue
            if attempted >= self.settings.comparison_detection_limit:
                reason = "comparison_budget_reached"
                break
            report, status = service.run(DetectionRequest(paper_id=paper_id, other_paper_id=other_paper_id,
                                                         comparison_id=comparison_id, evidence_mode=mode,
                                                         retry_failed=retry_failed), 1)
            attempted += report.attempted
            if report.failed:
                reason = report.comparisons[0].failure_reason or "comparison_failed"
                if status in {429, 503, 504} or reason == "provider_unavailable":
                    break
            elif not report.attempted and row["processing_status"] == "processing":
                reason = "work_in_progress"
        eligible = self.comparisons.eligible_comparisons(provenance_mode=mode, comparison_ids=checked_ids, limit=len(ids))
        details = {"comparison_ids": checked_ids, "eligible_comparison_ids": [row["comparison_id"] for row in eligible],
                   "attempted": attempted}
        if reason:
            return StageResult("partial" if eligible or reason == "comparison_budget_reached" else "failed",
                               details, reason, needs_resume=reason in {"work_in_progress", "rate_limited", "comparison_budget_reached",
                                                                       "provider_timeout", "provider_unavailable"})
        return StageResult("completed" if eligible else "empty", details, None if eligible else "no_verified_comparison")

    def generate_comparison(self, ids, mode):
        eligible = self.comparisons.eligible_comparisons(
            provenance_mode=mode, comparison_ids=ids, limit=self.settings.gap_max_comparisons,
        )
        if not eligible:
            return StageResult("empty", {"gap_ids": []}, "no_verified_comparison")
        eligible = [row for row in eligible if comparison_gap_bases(row, (row["left"], row["right"]))]
        if not eligible:
            return StageResult("empty", {"gap_ids": []}, "no_comparison_gap_basis")
        comparison_ids = [row["comparison_id"] for row in eligible]
        gaps, reused = self.gaps.generate(comparison_ids, mode)
        details = {"gap_ids": [gap.gap_id for gap in gaps], "comparison_ids": comparison_ids, "reused": reused}
        return StageResult("completed" if gaps else "empty", details, None if gaps else "no_gap_candidates")

    def generate_limitation(self, paper_id, mode, limit):
        self._admit(paper_id, mode)
        anchor_ids = [row["claim_id"] for row in self.db.research_claims.find(
            {"paper_id": paper_id, "category": {"$in": sorted(ANCHOR_CATEGORIES)}, "claim_id": {"$type": "string"}},
            {"_id": 0, "claim_id": 1},
        ).sort("claim_id", 1).limit(200)]
        anchors = self._trusted(paper_id, mode, claim_ids=anchor_ids)
        if not anchors:
            return StageResult("empty", {"gap_ids": [], "paper_id": paper_id}, "no_trusted_limitation_anchor")
        max_refs = min(limit, MAX_LIMITATION_CLAIMS)
        selected = [row["claim_id"] for row in anchors[:max_refs]]
        if len(selected) < max_refs:
            support = self._trusted(paper_id, mode, chunk_ids=list({row["chunk_id"] for row in anchors[:max_refs]}))
            selected = list(dict.fromkeys([*selected, *(row["claim_id"] for row in support)]))[:max_refs]
        refs = [ClaimReference(paper_id=paper_id, claim_id=claim_id) for claim_id in selected]
        gaps, reused = self.gaps.generate(None, mode, discovery_pathway="limitation", claim_refs=refs)
        details = {"gap_ids": [gap.gap_id for gap in gaps], "paper_id": paper_id, "reused": reused}
        return StageResult("completed" if gaps else "empty", details, None if gaps else "no_gap_candidates")

    def feasibility(self, gap_id, mode):
        assessment, reused = FeasibilityService(self.db, self.settings).assess(gap_id, mode)
        return StageResult("completed", {"assessment_id": assessment.assessment_id, "reused": reused})

    def critic(self, gap_id, mode, *, reevaluate_from=None):
        assessment, reused = CriticService(self.db, self.settings, embedder=self.embedder).assess(
            gap_id, mode, reevaluate_from, debate=self.settings.critic_pipeline_debate_enabled,
        )
        details = {"assessment_id": assessment.assessment_id, "assessment_status": assessment.status, "reused": reused}
        if assessment.status == "completed" and assessment.current and assessment.result is not None:
            return StageResult("completed", details)
        reason = assessment.failure_reason or "critic_unavailable"
        return StageResult("failed", details, reason, assessment.retry_after_seconds,
                           needs_resume=reason in {"rate_limited", "provider_timeout", "provider_unavailable"})
