# Research+ frontend

Local React frontend for an **AI-Powered Scientific Literature Gap Discovery System**. It has no database implementation, PDF processing, vector retrieval, LLM integration, API keys, or backend secrets. The browser calls only the configured FastAPI HTTP service.

## Folder tree

```text
Frontend/
├── .env.example
├── index.html
├── package.json
├── vite.config.js
└── src/
    ├── App.jsx
    ├── main.jsx
    ├── styles.css
    ├── config/api.js
    ├── services/apiClient.js
    └── mocks/exampleResponses.js
```

## Windows 11 / VS Code

Install the current Node.js LTS release. In VS Code, open this `Frontend` folder and run:

```powershell
npm install
npm run dev
```

Open the Vite URL shown in the terminal, normally `http://localhost:5173`, in Chrome or Brave. Build the production version with:

```powershell
npm run build
npm run preview
```

Optional: copy `.env.example` to `.env`, set `VITE_API_BASE_URL` to your FastAPI service, then restart the dev server.

## Confirmed paper API contract

All paths are centralised in `src/config/api.js`. The backend now exposes the Phase 9 analysis contract. The existing React analysis screen still expects the earlier synchronous response shape.

| Operation | Request | Successful response |
| --- | --- | --- |
| List papers | `GET /api/papers` | `{ "papers": [Paper], "total": 0, "skip": 0, "limit": 20 }` |
| Upload one PDF | `POST /api/papers/upload`, multipart field `file` | `PaperUploadResponse` |
| Start analysis | `POST /api/analysis`, `{ "paper_ids": ["reviewed-id"], "provenance_mode": "genuine" }` | `202 AnalysisProgress` with `run_id` |

When multiple PDFs are selected, the frontend sends one request per PDF to the single-file upload endpoint and keeps completed uploads visible if a later file fails.

`Paper` should include `id`, `filename` or `title`, `status` (`queued`, `processing`, `ready`, or `failed`), and optional `authors`, `year`, `pages`. The frontend accepts FastAPI `{ "detail": "..." }` errors or `{ "message": "..." }` errors.

```json
{
  "answer": "Brief evidence-grounded synthesis.",
  "evidence_sufficient": true,
  "insufficiency_reason": "Optional explanation when false.",
  "sections": {
    "methodologies": [{
      "claim": "A claim grounded in retrieved evidence.",
      "citations": [{
        "paper_id": "paper-123",
        "source": "Paper title or filename",
        "page": 7,
        "excerpt": "Optional cited passage."
      }]
    }],
    "findings": [], "limitations": [], "contradictions": [], "gaps": []
  }
}
```

The **Load example data** button is the only mock-data path and labels its results as examples; it never means that a backend is connected.

## Phase 9 integration

- Add explicit selection of one to three processed, reviewed papers with matching provenance. Persist the returned run ID across refresh.
- Poll `GET /api/analysis/{run_id}`. Present stage statuses and quota waits, and use `POST /api/analysis/{run_id}/continue` when continuation is available.
- Load `GET /api/analysis/{run_id}/results` and map ranked candidates, one-based evidence pages and exact quotations into the UI. Show assessment failures and abstention separately from ranking.

The JSON example above describes the current UI's example-data shape. The backend runbook documents the live request and response schemas and the Swagger smoke procedure. [Phase 9 API](../Backend/README.md#phase-9--pipeline-and-ranked-results)
