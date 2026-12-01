# AI-Powered Scientific Literature Gap Discovery System

A research-intelligence application that processes scientific papers, verifies extracted claims, and compares evidence across publications to surface potential research gap signals. Research gap detection has not been fully validated.

## Tech stack

- React and Vite frontend
- Python and FastAPI backend
- MongoDB Atlas, PyMongo, and Atlas Vector Search
- PyMuPDF and Sentence Transformers (`all-MiniLM-L6-v2`)
- Groq Qwen 3.8 27B and GPT-OSS-120B

## Key features

- PDF ingestion, layout-aware text extraction, chunking, and local embeddings
- Evidence-linked claim extraction, verification, and duplicate handling
- Semantic search and cross-paper claim comparison
- Scientific relationship classification and potential mismatch signals
- Reviewable research gap candidates from verified comparisons or documented limitations, with preliminary feasibility assessments

## Setup and run

From the project root in PowerShell, set up the backend:

```powershell
cd Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure `Backend/.env` with `MONGODB_URI`, `MONGODB_DATABASE`, `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL_NAME`, `VERIFIER_ENABLED`, `VERIFIER_MODEL_NAME`, and `FRONTEND_URL`. Use the placeholders and defaults in `Backend/.env.example`. Both models share the Groq API key.

Create the Atlas Vector Search index `paper_chunks_vector_index` on `paper_chunks` using [Backend/atlas_vector_index.json](Backend/atlas_vector_index.json), and wait until it is ready. Then initialize and validate the database index from `Backend`:

```powershell
python scripts/initialize_database.py
python scripts/validate_vector_index.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend in a second PowerShell terminal from the project root:

```powershell
cd Frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal. The frontend defaults to `http://127.0.0.1:8000`; set `VITE_API_BASE_URL` if the backend uses another address. API documentation is available at `http://127.0.0.1:8000/docs`.

## Testing

```powershell
# From Backend, with the virtual environment activated
python -m pytest -q

# From Frontend
npm test
```

See the [backend README](Backend/README.md) for API endpoints. Keep `.env` and credentials out of version control.

Papers start with unknown provenance and are excluded from genuine comparison discovery until reviewed and classified; see the backend README for the audited migration commands.
