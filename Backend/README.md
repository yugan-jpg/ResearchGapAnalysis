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

## API Endpoints

### Phase 1 — Backend Foundation

Establishes the backend infrastructure, database connectivity, and API health monitoring.

**Backend & MongoDB Health Check**

`GET /api/health`

Checks backend availability and database connectivity.

---

### Phase 2 — PDF Processing

Processes uploaded research papers into page-linked chunks. `layout-v2` records parser and engine versions, extraction quality, and source coordinates. Initial live validation produced 55 chunks from 16 usable pages and yielded source-grounded claims. [Extraction design, quality checks, and legacy recovery](pdf-ingestion.md)

**Upload Research Paper**

`POST /api/papers/upload`

Uploads a PDF and performs text extraction and chunking.

**List Research Papers**

`GET /api/papers`

Retrieves stored research papers.

**Research Paper Details**

`GET /api/papers/{paper_id}`

Retrieves metadata and processing information for a specific paper.

---

### Phase 3 — Embeddings & Semantic Search

Converts research text into vector embeddings and enables semantic retrieval using MongoDB Atlas Vector Search.

**Generate Embeddings**

`POST /api/embeddings/backfill`

Generates embeddings for pending research paper chunks.

**Semantic Search**

`POST /api/search/semantic`

Retrieves relevant research passages based on semantic similarity to a query.

---

### Phase 4 — Claim Extraction & Verification

Extracts scientific claims from research papers and independently verifies them against their source evidence.

**Extract Scientific Claims**

`POST /api/claims/extract/{paper_id}`

Extracts structured scientific claims from eligible paper chunks.

#### Structured output and controlled validation

Use these settings in your local `.env` for current claim extraction. The application and environment template still default to strict `json_schema` and two retries. Groq documents strict schema support for the configured `qwen/qwen3.8-27b`. [Groq supported models](https://console.groq.com/docs/structured-outputs#supported-models)

```dotenv
CLAIM_EXTRACTION_RESPONSE_FORMAT=json_object
LLM_MAX_RETRIES=1
```

In controlled live validation, automatic JSON-object correction recovered from a strict schema failure. A separate same-input comparison with retries disabled returned an upstream 400 in strict mode and seven independently accepted claims in JSON-object mode. These runs support the local preference. Extraction recall and comparative reliability across domains remain open.

An upstream 400 `json_validate_failed` permits one corrective dispatch in JSON-object mode when budget remains. Locally malformed output permits one correction in the selected mode. Transport retries and correction share `LLM_MAX_RETRIES + 1` total attempts per chunk. Both modes apply the same local schema, exact-quotation and completeness checks, and independent verification. Verifier acceptance records automated source support. Scientific truth and primary-evidence eligibility require separate review.

For a same-input format comparison, set `LLM_MAX_RETRIES=0` in both runs. Restart after changing formats. Hold the model, exact chunk text, prompt, and verifier settings constant. Use one explicit `chunk_ids` entry with `max_chunks: 1`. Use `retry_failed: true` for a failed chunk or `force: true` for a completed one in the validation environment. Compare grounded candidates and rejection counts before interpreting stored totals, which can reflect duplicates.

#### Extraction diagnostics

On failure, inspect `diagnostics` or the `failed_chunks` entries in a partial HTTP 200 response. They report the chunk ID, failure category, terminal upstream HTTP status, allowlisted provider error code, and cumulative attempt count. API HTTP 502 can carry upstream HTTP 400 `json_validate_failed`. Terminal warnings record the same sanitized fields.

`chunk_rejections` separates `evidence_mismatch` and `incomplete_claim`. A candidate that fails both counts once as an evidence mismatch. Verification counts are separate. `GET /api/claims/chunks/{paper_id}` returns saved diagnostics and rejection counts where available. A failed forced retry preserves the previous completed chunk state.

**Verify Scientific Claims**

`POST /api/claims/verify/{paper_id}`

Verifies extracted claims against their original source evidence.

**Chunk Processing Status**

`GET /api/claims/chunks/{paper_id}`

Retrieves paper chunks and their claim extraction statuses.

**Retrieve Scientific Claims**

`GET /api/claims/{paper_id}`

Retrieves extracted claims, source references, and verification information.

---

### Phase 5 — Structural Similarity

Identifies potentially comparable scientific claims across research papers using semantic and structural similarity.

**Discover Similar Claims**

`POST /api/comparisons/similar`

Discovers potentially comparable claims between selected research papers.

---

### Phase 6 — Contradiction Detection

Evaluates scientific relationships between comparable claims and identifies potential contradictions, methodological differences, and contextual mismatches.

**Evaluate Scientific Relationships**

`POST /api/comparisons/detect`

Evaluates comparable claims to determine their scientific relationship.

**Retrieve Comparisons**

`GET /api/comparisons`

Retrieves recorded scientific comparisons and evaluation results.

**Reevaluate Comparison**

`POST /api/comparisons/{comparison_id}/reevaluate`

Reassesses an existing comparison using current evidence.

---

### Phase 7 — Research Gap Generation & Feasibility Checker

Generates potential research gap candidates from verified comparisons or documented scientific limitations and evaluates their preliminary feasibility.

**Generate Research Gaps**

`POST /api/research-gaps/generate`

Generates evidence-linked research gap candidates through comparison-driven or limitation-driven discovery.

**List Research Gaps**

`GET /api/research-gaps`

Retrieves generated research gap candidates.

**Research Gap Details**

`GET /api/research-gaps/{gap_id}`

Retrieves a specific candidate, its scientific justification, and supporting evidence.

**Semantic Deduplication**

`GET /api/research-gaps/{gap_id}/deduplication`

Identifies potentially duplicate, paraphrased, or related research questions without modifying existing candidates.

**Feasibility Assessment**

`POST /api/research-gaps/{gap_id}/assess`

Evaluates methodological, technical, ethical, and practical feasibility.

**Retrieve Feasibility Assessments**

`GET /api/research-gaps/{gap_id}/assessments`

Retrieves recorded preliminary feasibility assessments for a candidate.

---

### Phase 8 — Devil's Advocate

Critically evaluates research gap candidates by retrieving potential counterevidence, challenging scientific assumptions, and identifying weaknesses or previously investigated questions.

**Perform Adversarial Evaluation**

`POST /api/research-gaps/{gap_id}/devils-advocate`

Evaluates a candidate's scientific premises, supporting evidence, counterevidence, and available feasibility context.

**Retrieve Adversarial Assessments**

`GET /api/research-gaps/{gap_id}/devils-advocate/assessments`

Retrieves the adversarial evaluation history of a research gap candidate.

**Adversarial Assessment Details**

`GET /api/research-gaps/{gap_id}/devils-advocate/assessments/{assessment_id}`

Retrieves an individual assessment, including its verdict, scientific objections, evidence references, and revision recommendations.

#### Manual Swagger validation

Run these checks only in the intended validation environment. The automated suite uses mocks. Choose a saved, current Phase 7 candidate from `GET /api/research-gaps?provenance_mode=genuine`. Confirm `current: true` with `GET /api/research-gaps/{gap_id}?provenance_mode=genuine`.

The critic waits up to `EMBEDDING_READINESS_TIMEOUT_SECONDS` for the shared encoder. The default is 60 seconds, and the accepted range is 1–300 whole seconds. After readiness, `CRITIC_RETRIEVAL_TIMEOUT_SECONDS` provides a fresh 20-second budget for index validation, encoding, Atlas queries, and claim selection. To apply changes to `Backend/.env`, stop Uvicorn with `Ctrl+C` and restart it from `Backend` in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Stage 1 — Cold and warm retrieval only.** From `Backend`, start a fresh diagnostic process with the current gap ID.

```powershell
$gapId = '<current-gap-id>'
.\.venv\Scripts\python.exe scripts\diagnose_critic_retrieval.py $gapId --provenance-mode genuine
```

The CLI retrieves and packs evidence twice using a single local encoder instance and the configured Atlas index. It performs read-only database operations, uses no critic quota, and creates no assessment. The first probe reports the actual cold readiness state. The second waits for readiness, then measures the warmed search in the same process. `--warm-wait-seconds` controls the separate wait between probes and defaults to 90. If the first request times out waiting for initialization, local model loading may still be running. A timed-out encode also retains its shared encoder slot until it finishes.

Compare `retrieval_config.embedding_readiness_timeout_seconds` and `retrieval_config.timeout_seconds` with `embedding_before`, `embedding_after`, `stage_ms`, `failed_stage`, `execution`, and `limitations`. If the readiness wait expires, Swagger returns HTTP 503 with `embedding_initialization_unavailable`, `failed_stage: initialization` in `retrieval`, and zero queries attempted. A deadline after readiness appears under `retrieval_deadline` in the retrieval limitations. Review `queries_completed`, `queries_at_limit`, `eligible_claims_by_paper`, `selected_claims_by_paper`, the packed claim identifiers, and `omissions`. The per-paper selected counts describe ranking before the context budget is applied. Four completed queries describe execution within the indexed corpus. Trusted-claim limits, provenance filtering, and context omissions can still leave coverage incomplete.

**Stage 2 — One critic evaluation.** After the offline contract regressions pass, confirm that the candidate and evidence are still current and check quota headroom for the evidence payload, prompt, schema, request wrapper, and configured completion reservation. The prior successful cold and warm retrieval observations stand. Start the updated backend and open [Swagger UI](http://127.0.0.1:8000/docs). Use `POST /api/research-gaps/{gap_id}/devils-advocate` for the candidate.

```json
{"provenance_mode":"genuine"}
```

To deliberately run a successor of an existing assessment, send the same POST with the predecessor ID instead.

```json
{"provenance_mode":"genuine","reevaluate_from":"<prior-assessment-id>"}
```

The successor is tied to the requested predecessor and the current inputs. Repeating that pair reuses its existing revision, including recorded failures. For the same inputs, explicitly selecting an expired processing assessment reclaims that assessment ID and lease. If the inputs changed, the request creates or reuses a successor linked to the prior ID. A live lease can return HTTP 409. Use `X-Assessment-ID` and `X-Assessment-Reused` to confirm whether the request used a new evaluation.

Read `GET /api/research-gaps/{gap_id}/devils-advocate/assessments/{assessment_id}?provenance_mode=genuine` for the recorded outcome. Confirm `prompt_version: devils-advocate-v3` and, for a completed assessment, `contract_details.version: critic-contract-v3`. Capture HTTP status, `result.verdict` when present, `retrieval.status`, evidence aliases and exact citations, `feasibility_status`, and `diagnostics`. `diagnostics.attempts` distinguishes provider-reported input, completion, and total tokens from estimated input, reserved completion, and the running provider/model total. For failures, record `failed_stage`, `validation_rule`, `output_field`, `violations`, `violation_count`, `violations_truncated`, `rate_limit_origin`, and `token_headroom` when available. The default is one provider dispatch, with zero retries. If this dispatch fails, review the aggregate diagnostics offline before undertaking any further validation. An incomplete search permits uncertainty or findings grounded in direct trusted primary evidence. An unfavorable verdict can be a successful scientific critique.

**Stage 3 — Distinct decisive evidence.** Use a different current genuine candidate whose trusted sources directly support or refute a material premise. Check that the cited quotation, page, source role, population, and method actually match the conclusion. Verify that evidence-based revision or rejection follows from the cited study even if retrieval coverage is incomplete. Document misses and abstentions along with defensible findings. A successful HTTP response demonstrates operation. Genuine comparison-driven discovery still requires a defensible candidate grounded in a verified comparison.

Historical assessments remain readable, with response redaction when original source provenance is no longer eligible. `retrieval_config.embedding_readiness_timeout_seconds` is null for assessments created before the independent budget was recorded. This validation protocol has to be exercised in the intended live environment before operational readiness can be established.

---

**API Documentation:** [Swagger UI](http://127.0.0.1:8000/docs)

All generated research gaps, feasibility assessments, and adversarial conclusions remain subject to scientific review.
