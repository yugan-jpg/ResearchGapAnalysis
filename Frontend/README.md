# Research+ frontend

Research+ is a React workspace for reviewing literature, running the Phase 9 pipeline, and inspecting ranked candidate gaps and exact evidence. It connects to FastAPI over HTTP. The browser does not need provider credentials.

## Run locally

Start the backend from `Backend` with its existing reviewed corpus and configuration.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Start the frontend in a second terminal from `Frontend`.

```powershell
npm install
npm run dev
```

Open [Research+](http://localhost:5173). If the API uses another address, set `VITE_API_BASE_URL` in `Frontend/.env` and restart Vite. The backend allows the configured frontend origin.

Use **Sign in** with an [operator-created account](../Backend/README.md#research-accounts), or select **Continue as Guest** to enter the shared workspace. **Log out** ends an account session. The theme toggle applies across the app and remembers the setting in this browser. Keep the frontend and API on the same site for cookie-based account sessions.

## Demonstrate with an existing run

1. Open **Analysis**, paste the existing run ID into **Open a saved run**, and select **Open run**. This reads progress only.
2. Open **Results** and select a ranked candidate. Inspect the **Overview**, **Evidence**, **Assessments**, and **Ranking** tabs. Select an evidence alias to jump to its exact quotation and page.
3. Refresh the browser. Research+ restores the run from the URL or local storage. To share a run address locally, use `http://localhost:5173/?run=<encoded-run-id>#results`. The API still controls access to the underlying data.

## Start or continue a run

- In **Paper Library**, search by title, author, or filename. Select one to three processed papers with reviewed provenance matching the chosen scope. Uploads in the library use the paper upload endpoint and appear after refresh.
- In **Analysis**, enter an optional run title, adjust the bounds in **Advanced settings** if needed, and start the run when authorized. The title labels the run. Evidence comes from the selected papers.
- The **Upload a PDF for analysis** action uses the Phase 9 multipart endpoint. Newly uploaded papers wait for provenance review. An authorized operator verifies the publication and classifies it using the backend review process. Use **Check review status** afterward. [Provenance review commands](../Backend/README.md#setup-and-run)
- The progress view displays the nine stages, quota timing, and item outcomes. Use **Continue run** after a quota cooldown or **Continue assessments** on an eligible saved partial run. Ranked candidates remain visible during the wait. Results refresh as further assessments complete.

The UI labels ranking as advisory and keeps missing, skipped, failed, and completed assessments distinct.

## API and checks

| Operation | Endpoint |
| --- | --- |
| List and upload library papers | `GET /api/papers`, `POST /api/papers/upload` |
| Start analysis | `POST /api/analysis`, `POST /api/analysis/upload` |
| Read progress and continue | `GET /api/analysis/{run_id}`, `POST /api/analysis/{run_id}/continue` |
| Read ranked results | `GET /api/analysis/{run_id}/results` |

```powershell
npm test
npm run build
```

The integration uses the existing Phase 9 data model. Browser fixture tests exercise interface mechanics separately from live provider and database validation. [API contract and Swagger smoke test](../Backend/README.md#phase-9--pipeline-and-ranked-results) · [Design system](DESIGN.md)
