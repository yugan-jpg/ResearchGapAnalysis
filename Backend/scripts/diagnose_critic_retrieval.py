"""Run a read-only cold and warm retrieval diagnostic for a saved Phase 7 candidate."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo.errors import PyMongoError

from app.core.config import get_settings
from app.db.mongodb import close_mongo_client, get_database
from app.modules.devils_advocate.service import CriticNotFound, CriticService
from app.modules.embeddings.errors import EmbeddingError
from app.modules.embeddings.service import get_embedding_service
from app.modules.research_gap_analysis.evidence import EvidenceUnavailable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gap_id", help="Current saved research-gap identifier")
    parser.add_argument("--provenance-mode", choices=("genuine", "synthetic"), default="genuine")
    parser.add_argument("--debate", action="store_true", help="Size the first debate turn, including its publication roster.")
    parser.add_argument("--warm-wait-seconds", type=int, choices=range(1, 181), metavar="SECONDS", default=90,
                        help="Separate readiness wait between probes (default: 90 seconds)")
    args = parser.parse_args(argv)

    settings = get_settings()
    embedder = get_embedding_service()
    try:
        service = CriticService(get_database(), settings, embedder=embedder)
        for label in ("cold", "warm"):
            wait_ms = 0
            if label == "warm":
                started = time.monotonic()
                try:
                    embedder.ensure_ready(args.warm_wait_seconds)
                except EmbeddingError:
                    print(json.dumps({"probe": "warm", "status": "not_started", "embedding_readiness": embedder.readiness}))
                    return 2
                wait_ms = round((time.monotonic() - started) * 1000)
            print(json.dumps({"probe": label, "pre_probe_readiness_wait_ms": wait_ms,
                              **service.diagnose_retrieval(args.gap_id, args.provenance_mode, debate=args.debate)}, indent=2),
                  flush=True)
    except CriticNotFound:
        print("The selected candidate was not found in that provenance mode.", file=sys.stderr)
        return 2
    except EvidenceUnavailable as error:
        print(f"Candidate evidence unavailable ({error.reason}).", file=sys.stderr)
        return 2
    except (PyMongoError, RuntimeError):
        print("The retrieval diagnostic could not access the configured evidence store.", file=sys.stderr)
        return 2
    finally:
        close_mongo_client()
    return 0


if __name__ == "__main__":
    sys.exit(main())
