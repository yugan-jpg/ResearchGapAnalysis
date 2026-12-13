"""Size a synthetic advisory review or run one separately approved provider dispatch."""

import argparse
import json
from pathlib import Path
import sys

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND / "tests")]

from app.core.config import get_settings
from app.modules.claim_extraction.errors import ClaimExtractionError
from app.modules.claim_extraction.llm_client import QwenClaimClient
from app.modules.devils_advocate import contract, evaluator, rebuttal
from app.modules.research_gap_analysis.jobs import failure_reason
from app.modules.research_gap_analysis.llm import structured
from app.schemas.devils_advocate import CriticOutput


def _show_synthetic_message(raw, api_key):
    if api_key:
        spellings = {api_key, json.dumps(api_key)[1:-1], json.dumps(api_key, ensure_ascii=False)[1:-1]}
        for spelling in sorted(spellings, key=len, reverse=True):
            raw = raw.replace(spelling, "[redacted]")
    # Escape terminal control characters and leave the original string with the validator.
    print(json.dumps({"synthetic_model_content": raw}), file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("supported", "requires_revision", "insufficient_evidence"))
    parser.add_argument("--dispatch-synthetic", action="store_true", help="Use one live request after explicit pilot approval.")
    parser.add_argument("--strict-schema-comparison", action="store_true",
                        help="Select strict JSON Schema for the supported fixture. Live use also requires --dispatch-synthetic.")
    parser.add_argument("--available-tokens", type=int, help="Verified safe provider/model token headroom after the safety margin.")
    parser.add_argument("--show-synthetic-output", action="store_true",
                        help="Display the assistant message locally on stderr for this synthetic dispatch.")
    parser.add_argument("--debate-preview", action="store_true", help="Size both models with a mocked initial review. Never dispatches.")
    args = parser.parse_args(argv)
    if args.debate_preview and args.dispatch_synthetic:
        parser.error("--debate-preview cannot dispatch.")
    if args.show_synthetic_output and not args.dispatch_synthetic:
        parser.error("--show-synthetic-output requires --dispatch-synthetic.")
    from test_critic_contract import synthetic_control

    configuration = get_settings()
    settings = evaluator.provider_settings(configuration)
    if args.strict_schema_comparison:
        if args.case != "supported" or settings.critic_max_completion_tokens != 4096:
            parser.error("The strict comparison requires the supported fixture and a 4096-token completion reserve.")
        settings = settings.model_copy(update={"critic_response_format": "json_schema"})
    payload, evidence, _, _, _, qualifiers, fixture_review = synthetic_control(args.case, debate=args.debate_preview)
    if args.dispatch_synthetic and (
        payload["provenance_mode"] != "synthetic" or any(not item.paper_id.startswith("synthetic-") for item in evidence)
    ):
        parser.error("Pilot dispatch requires the isolated synthetic fixture.")
    sizing = evaluator.request_size(settings, payload)
    print(json.dumps({"case": args.case, "provenance_mode": payload["provenance_mode"], **sizing}), flush=True)
    if args.debate_preview:
        initial, _ = contract.resolve(CriticOutput.model_validate(fixture_review), evidence, qualifier_refs=qualifiers,
                                      publication_groups=[], payload=payload)
        packed, size, omitted = rebuttal.pack(rebuttal.provider_settings(configuration), payload, initial)
        print(json.dumps({"rebuttal_model": rebuttal.MODEL, "fits": packed is not None,
                          "omitted_retrieved_claims": omitted, **size}), flush=True)
        return 0 if packed is not None else 2
    if not args.dispatch_synthetic:
        return 0
    if settings.llm_model_name != "qwen/qwen3.8-27b" or settings.llm_max_retries != 0:
        parser.error("The pilot requires Qwen 3.8 27B and zero retries.")
    json_mode = settings.critic_response_format == "json_object"
    if not json_mode and not args.strict_schema_comparison:
        parser.error("Strict JSON Schema dispatch requires --strict-schema-comparison.")
    if args.available_tokens is None or args.available_tokens < sizing["estimated_total_tokens"]:
        parser.error("Verified quota headroom must cover the full preflight estimate.")

    instructions, response_format = evaluator.request_contract()
    schema = response_format["json_schema"]["schema"]
    usage = []
    diagnostics = {}
    resolved = None

    def validate(output):
        nonlocal resolved
        resolved = contract.resolve(
            output, evidence, qualifier_refs=qualifiers,
            publication_groups=[[paper] for paper in sorted({item.paper_id for item in evidence})],
            payload=payload,
        )

    def record_validation(rule, location):
        diagnostics.update(rule=rule, location=location)

    def record_contract(error):
        if isinstance(error, contract.CriticValidationError):
            diagnostics["structural_failure"] = error.subtype
            reference_violations = [entry.model_dump(mode="json") for entry in error.entries
                                    if entry.rule == "invalid_evidence_reference"]
            if reference_violations:
                diagnostics["violations"] = reference_violations

    def parse_response(raw):
        if args.show_synthetic_output:
            _show_synthetic_message(raw, settings.llm_api_key.get_secret_value())
        return contract.parse_response(raw, schema, allow_output_wrapper=json_mode)

    try:
        evaluator.validate_provider(settings)
        structured(
            QwenClaimClient(settings), settings, CriticOutput, "gap_critique", instructions, payload, validate,
            assessment_timeout_seconds=settings.llm_timeout_seconds, assessment_name="synthetic critic pilot",
            json_mode=json_mode, response_format=response_format, compact_payload=True,
            json_contract=evaluator.json_contract() if json_mode else None,
            parse_response=parse_response,
            on_validation_failure=record_validation, on_contract_failure=record_contract,
            completion_options={"max_completion_tokens": settings.critic_max_completion_tokens,
                                "completion_token_field": settings.critic_completion_token_field, "on_attempt": usage.append},
        )
    except ClaimExtractionError as error:
        print(json.dumps({"failure_reason": failure_reason(error), "attempts": usage, "validation": diagnostics}))
        return 2
    result, details = resolved
    print(json.dumps({"attempts": usage, "expected_verdict": args.case, "result": result.model_dump(mode="json"),
                      "contract_details": details.model_dump(mode="json")}))
    return 0 if result.verdict == args.case else 1


if __name__ == "__main__":
    sys.exit(main())
