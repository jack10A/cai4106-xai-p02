# P02 Medical Fact Tracer - Web UI

Professional React/Next.js frontend + FastAPI backend for causal tracing with GPT-2 Medium and GPT-2 Large model selection.

## Quick start (Windows)

Double-click `run.cmd`, or from a terminal in the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The launcher:

- points the backend at the local `weights/gpt2-medium` and `weights/gpt2-large` folders when they exist,
- starts FastAPI (port 8000) and Next.js (port 3000) in separate windows so their logs stay visible,
- waits for both services and opens `http://localhost:3000`.

Useful flags:

```powershell
.\run.ps1 -Fresh        # stop whatever is on ports 8000/3000 first
.\run.ps1 -NoBrowser    # start the services only
```

If a service is already running, the launcher reuses it instead of starting a duplicate.

## App structure

- `/` — landing page introducing the research question, the three experiments, and a recorded real GPT-2 Medium trace ("The heart pumps blood"). No inference runs here.
- `/lab` — the interactive dashboard (Trace a fact, Compare models, Edit a fact, Saved research). The landing page links here, including deep links such as `/lab?view=trace` or `/lab?view=research`.

## 1) Backend (Python)

From project root:

```bash
pip install -r web/backend/requirements.txt
uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

The backend exposes the selected model lazily (the first validation/trace downloads it if needed) and keeps only one model in memory at a time. Switching models releases the previous model before loading the new one. Endpoints:
- `GET /api/health`
- `POST /api/validate`
- `POST /api/trace`
- `GET /api/rome-results` (reads saved notebook results; does not load a model)
- `GET /api/experiment-results` and `/api/experiment-assets/...` (serves the saved full-experiment bundle)

The UI model selector supports `gpt2-medium` (24 layers) and `gpt2-large` (36 layers); the layer navigator adapts to the selected model. The default is Medium. Large uses substantially more RAM/VRAM and may run slowly on CPU.

By default, model files are downloaded from Hugging Face into its normal cache. To use a downloaded and extracted ZIP snapshot instead, set one or both backend environment variables before starting Uvicorn:

PowerShell example:

```powershell
$env:GPT2_MEDIUM_PATH = "C:\path\to\extracted\gpt2-medium"
$env:GPT2_LARGE_PATH = "C:\path\to\extracted\gpt2-large"
uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

Each path must point to the extracted model folder containing the Hugging Face config, tokenizer, and weight files. The ZIP archives themselves are not loaded directly by the web app.

## 2) Frontend (Next.js)

```bash
cd web/frontend
npm install
npm run dev
```

Open http://localhost:3000

Optional env (`web/frontend/.env.local`):
```bash
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000
```

## Notes
- Swap control requires equal tokenized prompt length; UI validates this before running.
- Model weights are cached in memory after first load.
- Completed traces are cached on the backend (LRU, default 8 entries). Re-running the same settings returns instantly with a `Cached run` badge. Set `XAI_TRACE_CACHE_SIZE` to change the limit.
- The last completed trace is also saved in browser `localStorage`, so a page reload does not discard a 1-2 minute CPU run. Use "Clear saved trace" or "Reset defaults" to remove it.
- The Trace tab includes a ranked **Top hotspots** table (click a row to inspect it) with CSV export and heatmap PNG export.
- Input-derived numbers throughout the dashboard (probabilities, recovery, seed spreads, tracing controls, ROME edit results, and the newer analyses) carry a small **!** button with a plain-language explanation. Open it by click/tap or by focusing the button and pressing Enter/Space; close it by clicking outside or pressing Escape. The text distinguishes probability from accuracy, percentage points from percent recovery, and estimates from measurements.
- Each trace also computes these extra analyses:
  - **Logit lens ("decision point")** — p(target) read from the residual stream after every layer on a clean pass; shows when the answer first becomes readable (one cached forward pass, no extra loops).
  - **Paired ablation** — replaces clean subject/final activations with corrupted counterparts and measures dependence under that replacement (first seed). Restoration and ablation do not prove universal sufficiency or necessity.
  - **Attention-path dependence** — blocks final-position attention to subject tokens at one layer, then renormalises the remaining keys. This measures dependence on a selected path; comparison with MLP ablation does not uniquely separate storage from transport or establish a safe edit target.
  - **Head-level attribution patching ("which heads?")** — gradient × (clean − corrupt) on every attention head's `hook_z` ranks all heads by linearised causal effect (one backward pass); bar chart of the top 10 heads plus a layer × head heatmap, with an all-positions / subject-only toggle.
- **Paraphrase circuit test** (`POST /api/paraphrase-test`) — traces the fact and heuristic template rewrites (Gaussian only, same seed/noise), reporting peak layers and top-five overlap. This explores wording sensitivity; heuristic rewrites may change meaning and do not prove fact specificity.
- **Five-fact validation** — the report's live case study (five facts across four categories, seed 0) is archived in `gui_results/live_diagnostics/` with the per-fact JSON, CSV/Markdown tables and summary figure. Two facts are flagged there because the diagnostics degenerate: near-total corruption and a failed head-attribution approximation.
- The tracing core is shared in `p02_tracing_core.py`.

## Display the notebook ROME comparison

The GUI displays the multi-fact ROME-style edit results and the full notebook/bonus artifacts; it does not run those experiments itself. Run the notebook's final packaging cell after the results already exist. It collects saved CSV, JSON, and PNG files into `gui_experiment_results.zip` without rerunning the analyses. Extract that ZIP into the project root, creating `gui_results/manifest.json` and `gui_results/artifacts/`.

The main experiment-results page reads that bundle. For the dedicated ROME chart, the backend also looks for `rome_multifact_medium_vs_large.csv` at:

```text
outputs/rome_multifact_medium_vs_large.csv
```

The page shows a model/layer-choice chart and per-edit table. To use a different CSV location, set `ROME_RESULTS_PATH` before starting the backend. To serve the bundle from another directory, set `XAI_RESULTS_DIR` to its extracted `gui_results` folder. Both result artifacts and the bundle are separate from the GPT-2 weight archives.
