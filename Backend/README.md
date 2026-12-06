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

Processes uploaded research papers, extracts text, and organizes content into page-linked chunks.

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

---

**API Documentation:** [Swagger UI](http://127.0.0.1:8000/docs)

All generated research gaps, feasibility assessments, and adversarial conclusions remain subject to scientific review.
