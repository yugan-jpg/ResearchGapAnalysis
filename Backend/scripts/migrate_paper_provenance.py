"""Review and explicitly apply paper provenance classifications."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo.errors import PyMongoError

from app.db.mongodb import close_mongo_client, get_database


KNOWN_SYNTHETIC = {
    "b3dea9a2-9d2a-458a-a98f-6f1765b8c468": "Synthetic_Paper_A.pdf",
    "4dac0c85-21cd-4b29-a2db-8bf39f8b475e": "Synthetic_Paper_B.pdf",
}


def classify(database, targets, *, reason, apply=False, only_unclassified=False):
    report = {"planned": 0, "applied": 0, "skipped": 0, "items": []}
    for paper_id, expected_filename, desired in targets:
        paper = database.papers.find_one({"paper_id": paper_id})
        if not paper or paper.get("original_filename") != expected_filename:
            report["skipped"] += 1
            report["items"].append((paper_id, "missing or filename mismatch"))
            continue
        previous = paper.get("provenance")
        if previous == desired:
            report["skipped"] += 1
            report["items"].append((paper_id, "already classified"))
            continue
        if only_unclassified and previous not in (None, "unknown"):
            report["skipped"] += 1
            report["items"].append((paper_id, "existing classification preserved"))
            continue
        if desired not in {"genuine", "synthetic", "unknown"}:
            raise ValueError("Invalid provenance.")
        report["planned"] += 1
        report["items"].append((paper_id, f"{previous or 'unclassified'} -> {desired}"))
        if apply:
            previous_filter = {"provenance": previous} if "provenance" in paper else {"provenance": {"$exists": False}}
            result = database.papers.update_one(
                {"_id": paper["_id"], "paper_id": paper_id, "original_filename": expected_filename, **previous_filter},
                {"$set": {"provenance": desired},
                 "$push": {"provenance_history": {"at": datetime.now(timezone.utc), "previous": previous,
                                                  "new": desired, "reason": reason}}},
            )
            if result.modified_count != 1:
                raise RuntimeError("A paper changed during classification. Review and retry.")
            report["applied"] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--known-synthetic", action="store_true")
    group.add_argument("--initialize-unknown", action="store_true")
    group.add_argument("--paper-id")
    parser.add_argument("--provenance", choices=["genuine", "synthetic", "unknown"])
    parser.add_argument("--expected-filename")
    parser.add_argument("--reason")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.paper_id and (not args.provenance or not args.expected_filename or not (args.reason or "").strip()):
        parser.error("--paper-id requires --provenance, --expected-filename and --reason")
    if not args.paper_id and (args.provenance or args.expected_filename or args.reason):
        parser.error("Manual classification options require --paper-id")
    try:
        database = get_database()
        if args.known_synthetic:
            targets = [(pid, filename, "synthetic") for pid, filename in KNOWN_SYNTHETIC.items()]
            reason = "Verified synthetic fixture by paper ID and filename"
        elif args.initialize_unknown:
            papers = database.papers.find({"provenance": None}, {"paper_id": 1, "original_filename": 1})
            targets = [(paper["paper_id"], paper.get("original_filename"), "unknown") for paper in papers]
            reason = "Initialize unclassified historical paper as unknown"
        else:
            targets = [(args.paper_id, args.expected_filename, args.provenance)]
            reason = args.reason.strip()
        report = classify(database, targets, reason=reason, apply=args.apply,
                          only_unclassified=args.known_synthetic or args.initialize_unknown)
        for paper_id, message in report["items"]:
            print(f"{paper_id}: {message}")
        print(f"Planned: {report['planned']}; applied: {report['applied']}; skipped: {report['skipped']}")
    except (PyMongoError, RuntimeError):
        raise SystemExit("Provenance operation failed. Check database connectivity and retry.")
    finally:
        close_mongo_client()


if __name__ == "__main__":
    main()
