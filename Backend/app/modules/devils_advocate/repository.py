"""Versioned assessment storage using the existing MongoDB lease pattern."""

from app.modules.contradiction_detection.repository import _digest
from app.modules.research_gap_analysis.jobs import WorkInProgress, acquire, finish

TERMINAL_STATUSES = ("completed", "incomplete", "unavailable", "failed", "stale")


class CriticRepository:
    def __init__(self, database, settings):
        self.collection = database.devils_advocate_assessments
        self.settings = settings

    def get(self, assessment_id, mode):
        return self.collection.find_one({"_id": assessment_id, "provenance_mode": mode})

    def latest(self, fingerprint):
        return self.collection.find_one({"input_fingerprint": fingerprint}, sort=[("revision", -1)])

    def successor(self, fingerprint, prior_id):
        return self.collection.find_one({"input_fingerprint": fingerprint, "reevaluated_from": prior_id},
                                        sort=[("revision", 1)])

    def has_newer_completed(self, record):
        return self.collection.find_one({"input_fingerprint": record["input_fingerprint"], "status": "completed",
                                         "revision": {"$gt": record["revision"]}}, {"_id": 1}) is not None

    def reserve(self, fingerprint, revision, fields, *, debate=False):
        key = "critic:" + _digest([fingerprint, revision])
        timeout_seconds = (self.settings.embedding_readiness_timeout_seconds + (2 if debate else 1) * self.settings.critic_timeout_seconds
                           + 3 * self.settings.critic_retrieval_timeout_seconds)
        return acquire(self.collection, key, {**fields, "assessment_id": key, "input_fingerprint": fingerprint,
                                               "revision": revision}, self.settings, reusable_statuses=TERMINAL_STATUSES,
                       timeout_seconds=timeout_seconds, identity_fields=("reevaluated_from",))

    def checkpoint(self, job, values):
        updated = self.collection.update_one({"_id": job["_id"], "status": "processing", "lease_id": job["lease_id"]},
                                             {"$set": values})
        if updated.matched_count != 1:
            raise WorkInProgress("Processing ownership changed; retry the request.")

    def finish(self, job, values):
        return finish(self.collection, job, values)

    def page(self, gap_id, mode, status, verdict, after, limit):
        query = {"gap_id": gap_id, "provenance_mode": mode}
        if after:
            query["_id"] = {"$gt": after}
        if status:
            query["status"] = {"$in": ["completed", "stale"]} if status == "stale" else status
        if verdict:
            query["result.verdict"] = verdict
        rows = list(self.collection.find(query).sort("_id", 1).limit(limit + 1))
        return rows[:limit], rows[limit - 1]["_id"] if len(rows) > limit else None
