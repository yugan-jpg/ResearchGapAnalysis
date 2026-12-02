# Scientific Literature Gap Discovery — Backend

FastAPI service for PDF ingestion, semantic search, evidence-grounded claim verification, and cross-paper scientific comparisons.

## Tech stack

Python, FastAPI, MongoDB Atlas, PyMongo, PyMuPDF, Sentence Transformers (`all-MiniLM-L6-v2`), and Groq models Qwen 3.8 27B and GPT-OSS-120B.

## Key features

- Layout-aware PDF extraction and 384-dimensional local embeddings
- Claim extraction, independent verification, and source provenance
- Semantic search, trusted-claim selection, and duplicate handling
- Cross-paper similarity, relationship classification, and potential mismatch signals
- Evidence-linked, unverified gap candidates and preliminary feasibility assessments

## Setup and run

From `Backend` in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure `.env` with `MONGODB_URI`, `MONGODB_DATABASE`, `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL_NAME`, `VERIFIER_ENABLED`, `VERIFIER_MODEL_NAME`, and `FRONTEND_URL`. Both models use the same Groq API key. Additional settings are in `.env.example`. Keep credentials out of version control.

Create or update the Atlas Vector Search index `paper_chunks_vector_index` on `paper_chunks` using [atlas_vector_index.json](atlas_vector_index.json), then wait until it is ready. If using another name, set `VECTOR_SEARCH_INDEX_NAME`.

```powershell
python scripts/initialize_database.py
python scripts/validate_vector_index.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Swagger UI is available at `http://127.0.0.1:8000/docs`.

Papers start with `unknown` provenance and are excluded from genuine comparison discovery. Review these dry runs before adding `--apply` to persist audited changes:

```powershell
python scripts/migrate_paper_provenance.py --known-synthetic
python scripts/migrate_paper_provenance.py --initialize-unknown
python scripts/migrate_paper_provenance.py --paper-id "<paper-id>" --expected-filename "<filename>" --provenance genuine --reason "Reviewed publication"
```

For synthetic fixtures, set `evidence_mode` to `synthetic` in both `/api/comparisons/similar` and `/api/comparisons/detect`; both papers must be synthetic. Ordinary comparison listings include historical records, with changed context marked stale. Future downstream consumers should use `trusted_claims` and `ComparisonRepository.eligible_comparisons` rather than interpreting raw listings as trusted evidence. Verified relationships do not automatically constitute research gaps.

## API endpoints

| Method | Endpoint |
|---|---|
| GET | `/api/health` |
| POST | `/api/papers/upload` |
| GET | `/api/papers` |
| GET | `/api/papers/{paper_id}` |
| POST | `/api/embeddings/backfill` |
| POST | `/api/search/semantic` |
| POST | `/api/claims/extract/{paper_id}` |
| POST | `/api/claims/verify/{paper_id}` |
| GET | `/api/claims/chunks/{paper_id}` |
| GET | `/api/claims/{paper_id}` |
| POST | `/api/comparisons/similar` |
| POST | `/api/comparisons/detect` |
| GET | `/api/comparisons` |
| POST | `/api/comparisons/{comparison_id}/reevaluate` |
| POST | `/api/research-gaps/generate` |
| GET | `/api/research-gaps` |
| GET | `/api/research-gaps/{gap_id}` |
| GET | `/api/research-gaps/{gap_id}/deduplication` |
| POST | `/api/research-gaps/{gap_id}/assess` |
| GET | `/api/research-gaps/{gap_id}/assessments` |

Gap generation defaults to the comparison pathway with `comparison_ids`. For `discovery_pathway: "limitation"`, supply one to six independently verified `claim_refs` (each with `paper_id` and `claim_id`) from the same provenance mode, including a limitation, uncertainty, or future-research anchor. A source passage can qualify a question, but only a trusted claim can anchor it. Either pathway may return zero candidates. Feasibility assessment uses the same endpoint for both.

The provisional gap-generation settings in `.env.example` use `GAP_GENERATION_MODEL_NAME=openai/gpt-oss-120b`, `GAP_GENERATION_REASONING_EFFORT=medium`, and `GAP_GENERATION_MAX_COMPLETION_TOKENS=4096` for both pathways. Omit the model override to use `LLM_MODEL_NAME`. Omit the reasoning or completion setting to use the provider default. Allow quota for input plus output, including verification requests that share the same model. `GAP_MAX_CANDIDATES` defaults to three and `GAP_GENERATION_TIMEOUT_SECONDS` defaults to 180. Use `provenance_mode: "synthetic"` for isolated testing. Candidates and feasibility estimates require scientific review. Use only current evidence.

Gap generation includes verified context within the evidence budget. The response `outcome` distinguishes fresh results from reused results, including valid empty results. After a prompt version or model payload change, submit the same request for a fresh run. Earlier runs remain available for audit. Check `X-Evidence-Outcome` on evidence conflicts and `X-Validation-Outcome` on rejected model responses.

Current feasibility assessments disclose unverified requirements and return preliminary verdicts. Candidate deduplication is an on-demand check of current records in the same provenance mode. Set `scope` to `same_run`, `other_runs`, or `all`, and pass `next_after` as `after` for the next page. The local encoder and question scope checks classify exact wording, potential paraphrases, related questions, and distinct questions. Potential matches require scientific review. The check preserves candidates and assessments and uses no LLM or Atlas vector index. Optional thresholds are `GAP_DEDUP_RELATED_THRESHOLD=0.72` and `GAP_DEDUP_POTENTIAL_THRESHOLD=0.88`. The initializer can add the ordinary `gap_provenance_cursor` index to speed up pagination. Existing records require no migration or embedding backfill.

## Testing

```powershell
python -m pytest -q
```

Live Atlas and Groq tests are opt-in. Model assessments and mismatch signals require scientific review.
