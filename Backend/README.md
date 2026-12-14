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

## Research accounts

Create a demo account from `Backend` with the configured MongoDB connection. The command prompts for the email and password without putting the password in shell history.

```powershell
.\.venv\Scripts\python.exe scripts\create_user.py
```

Account endpoints are `POST /api/auth/login`, `GET /api/auth/session`, and `POST /api/auth/logout`. The account uses a salted scrypt hash. An HttpOnly browser cookie identifies a revocable session with an eight-hour server expiry. This login coexists with the shared guest workspace and its existing API access model.

For local use, open `http://localhost:5173` and keep `FRONTEND_URL` set to that exact origin. For hosted sign-in, serve the frontend and API over HTTPS on the same site and set `FRONTEND_URL` to the deployed frontend origin. Apply a login request rate limit at the reverse proxy for an internet-facing deployment.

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
Verified claim-scope, evidence–method, population/context, and cross-field mismatches can support comparison-driven questions. A mismatch can motivate a question about scope or comparability when the evidence establishes a meaningful unresolved issue. An empty result is valid when the available comparisons do not support a question.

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

The CLI retrieves and packs evidence twice using a single local encoder instance and the configured Atlas index. It performs read-only database operations, uses no critic quota, and creates no assessment. The first probe reports the cold readiness state. The second waits for readiness, then measures the warmed search. `--warm-wait-seconds` defaults to 90. Local loading can continue after a readiness timeout, and an encode that times out retains its slot until it finishes. Check `context_fits`, `safe_token_budget` and `request_preflight.estimated_total_tokens` before dispatch.

Compare `retrieval_config.embedding_readiness_timeout_seconds` and `retrieval_config.timeout_seconds` with `embedding_before`, `embedding_after`, `stage_ms`, `failed_stage`, `execution`, and `limitations`. If the readiness wait expires, Swagger returns HTTP 503 with `embedding_initialization_unavailable`, `failed_stage: initialization` in `retrieval`, and zero queries attempted. A deadline after readiness appears under `retrieval_deadline` in the retrieval limitations. Review `queries_completed`, `queries_at_limit`, `eligible_claims_by_paper`, `selected_claims_by_paper`, the packed claim identifiers, and `omissions`. The per-paper selected counts describe ranking before the context budget is applied. Four completed queries describe execution within the indexed corpus. Trusted-claim limits, provenance filtering, and context omissions can still leave coverage incomplete.

**Stage 2 — One approved critic evaluation.** Use Qwen 3.8 27B, `CRITIC_RESPONSE_FORMAT=json_object`, and zero retries. Set `CRITIC_TOKENS_PER_MINUTE` to the actual account/model limit. The example uses 8,000 TPM, which gives a fresh-window budget of 7,200 with the 90% safety setting. The `CRITIC_MAX_COMPLETION_TOKENS=3072` completion reserve counts toward that cap. The packer keeps original premises, quotations and qualifiers whole. It shares overlapping windows from the same source and prioritizes retrieved exact claims and relevant feasibility when adjacent context cannot all fit. Omitted retrieved claims or adjacent windows make coverage incomplete. If the required pack exceeds the token budget, the critic returns an incomplete assessment with `critic_token_budget` before dispatch. Compare the preflight estimate with current safe headroom before posting. [Swagger UI](http://127.0.0.1:8000/docs)

```json
{"provenance_mode":"genuine"}
```

To deliberately run a successor of an existing assessment, send the same POST with the predecessor ID instead.

```json
{"provenance_mode":"genuine","reevaluate_from":"<prior-assessment-id>"}
```

The successor is tied to the requested predecessor and the current inputs. Repeating that pair reuses its existing revision, including recorded failures. For the same inputs, explicitly selecting an expired processing assessment reclaims that assessment ID and lease. If the inputs changed, the request creates or reuses a successor linked to the prior ID. A live lease can return HTTP 409. Use `X-Assessment-ID` and `X-Assessment-Reused` to confirm whether the request used a new evaluation.

Read `GET /api/research-gaps/{gap_id}/devils-advocate/assessments/{assessment_id}?provenance_mode=genuine`. New assessments use `devils-advocate-review-v1` and completed records include `contract_details.version: critic-review-v1`. The response contains a short advisory recommendation, concerns and suggested improvements. Summary and concern citations resolve to exact quotations from the supplied trusted claims. Review those quotations, their qualifiers, and actual search coverage before using the recommendation. A recommendation to explore leaves novelty unverified. `diagnostics.attempts` records estimated and provider-reported usage separately. Failures can include the response mode, sanitized field paths, bounded alias violations and quota diagnostics.

**Offline sizing.** The synthetic runner uses isolated fixture evidence and defaults to sizing without dispatch.

```powershell
.\.venv\Scripts\python.exe scripts\critic_v4_pilot.py supported
```

On the genuine case, verify whether the cited evidence supports the concern at the stated scope and whether the proposed improvements address it. Insufficient evidence can be a completed advisory review. The pipeline preserves earlier results if the reviewer fails. New reviews affect only the critic ranking factor. Historical assessments retain their existing fields and ranking behavior.

Historical assessments remain readable, with response redaction when original source provenance is no longer eligible. `retrieval_config.embedding_readiness_timeout_seconds` is null for assessments created before the independent budget was recorded. This validation protocol has to be exercised in the intended live environment before operational readiness can be established.

**Optional two-model review.** Add `"debate": true` to the standalone POST. The existing Qwen review runs first. Both models receive the publication and passage behind each citation. GPT-OSS 120B checks Qwen's objections against those sources and returns the final advisory recommendation. Each stage allows one provider request. An incomplete rebuttal leaves the validated Qwen result available and sets `debate.status` to `incomplete`. A completed debate exposes Qwen's argument as `debate.initial_review` and the GPT-OSS rebuttal as `result`. Both reviewers can cite qualifying passages, which the backend returns separately in `context_refs`. Ranking uses the final recommendation once. The pipeline uses a single critic unless `CRITIC_PIPELINE_DEBATE_ENABLED` is explicitly enabled.

From `Backend`, size both requests without dispatching using `.\.venv\Scripts\python.exe scripts\critic_v4_pilot.py supported --debate-preview`. Actual Qwen usage is under `diagnostics.attempts`. Rebuttal estimates and usage are under `debate` and `debate.diagnostics.attempts`. GPT-OSS uses low reasoning effort by default and reserves 2,560 total completion tokens for reasoning and the visible answer. Provider-reported reasoning tokens are part of the completion count. Verify account-specific GPT-OSS limits before a live test. [Groq reasoning options](https://console.groq.com/docs/reasoning) · [Groq rate limits](https://console.groq.com/docs/rate-limits)

### Phase 9 — Pipeline and ranked results

Run the MVP with one Uvicorn worker. Analysis checkpoints use the existing `analysis_runs` collection. An initialized database needs no new indexes or migration for this phase. Keep the existing provider credentials, independent verifier, token limits and Atlas Vector Search configuration. The pipeline uses the same provider/model quota monitor as the standalone phases.

| Endpoint | Input | Response |
| --- | --- | --- |
| `POST /api/analysis` | JSON `AnalysisStart` | `202 AnalysisProgress` |
| `POST /api/analysis/upload` | One multipart `file`, with analysis options as query parameters | `202 AnalysisProgress` |
| `GET /api/analysis/{run_id}` | No body | `200 AnalysisProgress` |
| `POST /api/analysis/{run_id}/continue` | No body | `202 AnalysisProgress` |
| `POST /api/analysis/{run_id}/continue?critic_assessment_id={assessment_id}` | A current, completed standalone reevaluation for a failed critic checkpoint | `202 AnalysisProgress` |
| `GET /api/analysis/{run_id}/results` | No body | `200 AnalysisResults`, including available partial results |

```json
{
  "paper_ids": ["reviewed-paper-id"],
  "provenance_mode": "genuine",
  "question": "Sampling comparability demo",
  "max_chunks_per_paper": 2,
  "max_comparisons": 2,
  "max_assessments": 3,
  "include_critic": true
}
```

`paper_ids` requires one to three distinct, processed IDs from the same reviewed provenance. `provenance_mode` defaults to `genuine`. Use `synthetic` explicitly for synthetic papers. `question` is optional and serves as the run label. The three bounds default to 2, 2, and 3 and accept 1–4, 1–4, and 1–5 respectively. The last bound applies per assessment stage. The upload route reuses PDF ingestion and can reuse exact duplicates. Newly uploaded PDFs wait in `awaiting_provenance` until classified through the existing operator review workflow.

**Progress.** `AnalysisProgress` includes `run_id`, the normalized `request`, `status`, `active_stage`, `stages`, `can_continue`, `reason`, `retry_after_seconds`, and UTC creation and update times. Stages cover ingestion, embeddings, extraction and independent verification, structural similarity, contradiction detection, gap generation, feasibility, Devil's Advocate, and ranking. Each stage carries a status and `units`. Unit results include `key`, `status`, `reason`, `details`, and `retry_after_seconds`. Details include stage-specific counts or persisted IDs. Stage and unit statuses distinguish empty work, partial work, skips, and failures.

Poll every few seconds while the run is `queued` or `running`. A pass works on at most ten sequential work items. `paused` indicates a pass limit, additional work, a busy worker, a quota wait, or expired ownership after interruption. Continue explicitly when `can_continue` is true. The service reuses completed checkpoints and the previous phases' cached work. An active lease or missing provenance review returns `409`. A pending quota wait returns `429` with `Retry-After`. `completed`, `partial`, and `failed` are terminal. A partial run can contain valid ranked candidates even when the critic failed.

Extraction uses the requested chunk budget on pending chunks, favors distinct methods, results, discussion, and limitation sections, and reuses completed chunks. Structural discovery scans bounded pages in both directions and considers new pairs alongside current cached comparisons. The similarity stage reports how many claims it scanned and whether more remain.

Gap generation uses `GAP_GENERATION_MAX_REQUEST_TOKENS` (default `7200`) as a ceiling for the estimated input plus the configured completion reserve. A lower known safe provider/model limit takes precedence. Both evidence pathways preserve trusted claims and their original source passages first. They remove redundant fields or neighboring context when needed. Temporary quota shortages can defer a unit. If the required evidence still exceeds the ceiling, the unit records `gap_token_budget_exceeded` and the pipeline continues with other work. Earlier candidates remain available. Restart with the updated code and continue the same run ID to retry an existing deferred gap unit.

When a draft claims external performance was never evaluated, a bounded check of its source papers can find reported evaluations and withhold that draft. This check makes no additional model request. It covers explicit external-evaluation claims and leaves existing saved candidates available for review.

A partial run with quota-blocked assessments can recover once through **Continue assessments** after its cooldown. Recovery revisits only eligible failed assessment checkpoints and refreshes ranking once. Completed candidate generation and other completed stages remain available.

Feasibility uses JSON-object mode with local schema, citation, and operational-uncertainty checks. The configured retry limits still apply, with at most two provider attempts per assessment. The original candidate identity and completed feasibility results remain reusable.

Feasibility and Devil’s Advocate can defer an assessment for a known quota wait of at most two minutes. Continue after the cooldown for one quota retry of that unit. Previously completed work remains available while waiting. Oversized requests, execution failures, and invalid judgments retain their individual outcomes. The results endpoint recomputes rankings from current assessments. Eligible historical partial runs can reopen failed feasibility schema checks, quota-delayed assessments with a recorded short wait, and assessments skipped due to earlier quota limits. Open the saved run and use **Continue assessments** when available.

**Results.** `AnalysisResults` includes `run`, `candidates`, `warnings`, and `interpretation_status: "unverified"`. Each candidate has the current `gap`, its `ranking`, nullable `feasibility` and `critic` assessments, and each stage's nullable outcome. Use `gap.evidence` for exact quotations, one-based page numbers, paper IDs and chunk IDs. Trusted claim evidence adds claim IDs, and comparison evidence adds the comparison ID. Critic citations resolve against `critic.evidence`. Candidate and assessment freshness are checked when results are read.

#### Targeted assessment smoke test

Restart the backend with one worker. In [Swagger](http://127.0.0.1:8000/docs), choose one existing current gap with a feasibility schema failure and one current gap with a quota-limited critic assessment. Use separate provider quota windows for the two requests.

1. Call `POST /api/research-gaps/{gap_id}/assess` with `{"provenance_mode":"genuine"}`. Inspect the returned `status`, unknown requirements, and citation aliases. Read `GET /api/research-gaps/{gap_id}/assessments` to confirm the stored outcome.
2. Call `POST /api/research-gaps/{gap_id}/devils-advocate` with `{"provenance_mode":"genuine","reevaluate_from":"critic:<prior-assessment-id>"}`. Inspect `status`, retrieval coverage and cited evidence, or the execution diagnostics if it fails. Follow `Retry-After` if present. Read the assessment history with `GET /api/research-gaps/{gap_id}/devils-advocate/assessments`.

These calls validate the standalone services. A paused run can continue normally after quota replenishes. After an exhausted quota retry or a terminal critic failure, you can authorize a fresh-window retry by posting a standalone reevaluation for the saved gap. Once it completes, pass its assessment ID to `POST /api/analysis/{run_id}/continue?critic_assessment_id={assessment_id}` to update the failed checkpoint. That call only attaches the validated result. Reload Results to see the updated ranking. The original failed assessment remains in critic history.

Ranking is deterministic and sends no model request. It starts at 50 and adds each known factor's `weight × (value − 0.5)`. The weights are 20 for significance, 25 for evidence strength, 15 for methodological relevance, 10 for corpus novelty, 10 for feasibility and 20 for the critic. Unknown or unavailable factors add zero. Negative findings can lower the score. The result includes each factor's state, rationale, adjustment, and citation aliases when available. Ties use assessed weight and then gap ID. The score is advisory and corpus-limited. The results show up to twelve current candidates from the work performed.

#### Authorized Swagger smoke test

1. From `Backend`, start the API with `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1`. Use the normal initialized database and confirm the verifier and provider quotas. [Swagger UI](http://127.0.0.1:8000/docs)
2. In Swagger, call `GET /api/papers?limit=100`. Select a processed `genuine` paper with a verified limitation for the first smoke. Select two reviewed independent papers when testing the comparison branch.
3. Execute `POST /api/analysis` with the JSON above and actual paper IDs. Copy the returned run ID. Poll `GET /api/analysis/{run_id}`. If paused, check the reason and quota, then call `POST /api/analysis/{run_id}/continue` when allowed.
4. Call `GET /api/analysis/{run_id}/results`. Inspect evidence quotations, page numbers, rank factors and assessment outcomes. If the critic fails, confirm the candidate and feasibility result remain visible.
5. To exercise PDF intake separately, use `POST /api/analysis/upload`. Verify an unreviewed PDF remains in `awaiting_provenance`. Use the documented provenance review process, then continue with the same run ID.

This bounded path samples documents and comparisons. Empty outcomes can reflect a limited scan or the absence of an eligible anchor. Phase 8 live scientific validation, comprehensive discovery and scientific benchmarking remain separate.

---

**API Documentation:** [Swagger UI](http://127.0.0.1:8000/docs)

All generated research gaps, feasibility assessments, and adversarial conclusions remain subject to scientific review.
