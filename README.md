# P02 medical fact localisation in GPT-2

CAI4106 project investigating which activations influence medical-fact completion in GPT-2 Medium and Large, and whether localisation changes under Gaussian subject corruption versus same-category subject replacement.

**Live demo:** https://xai-p02-explorer.streamlit.app/ - a saved-run explorer over the artifacts in
`gui_results/` (no model, no API key; it replays the committed runs). The real tracer runs locally,
see Run it below.

![Saved-run explorer](xai-demo-screenshot.png)


**Current evidence:** five-seed core analyses retain 25 Medium and 26 Large prompts; extended analyses retain 99 and 119. Strong restoration identifies influential locations under an intervention, not a unique storage site or a guaranteed editing target. A five-fact live-GUI case study (GPT-2 Medium, seed 0) is archived in `gui_results/live_diagnostics/`; the saved notebook experiments were not rerun for this documentation update.

## Demo

A screen recording of the project walkthrough, the packaged submission and the same files in one
folder: https://drive.google.com/drive/folders/1-PcBpL6Dmcs0CS0epDhJr5WNLKg5yzi2?usp=sharing
(the recording and the 363 MB submission zip are too large for GitHub, so they live there).

## Run it

Two interfaces, both over the same tracing core (`p02_tracing_core.py`):

```bash
# Streamlit fallback UI
pip install streamlit numpy matplotlib torch transformer_lens
streamlit run P02_medical_localization_app.py

# Primary UI: FastAPI backend + Next.js dashboard
cd web/backend && pip install -r requirements.txt && uvicorn main:app --port 8000
cd web/frontend && npm ci && npm run dev        # http://localhost:3000
```

Both need GPT-2 weights: the backend downloads `gpt2-medium` / `gpt2-large` from Hugging Face on
first use, or you point it at local snapshots with `GPT2_MEDIUM_PATH` / `GPT2_LARGE_PATH`. There is
no hosted deployment: the model is 1.5 GB (Medium) to 3 GB (Large) and has to run next to the
backend, so the app is meant to be run locally rather than on a free hosting tier.

## Documents

- [Technical report](REPORT.md) and [six-page PDF](REPORT.pdf).
- [Stakeholder memo](MEMO.md) and [one-page PDF](MEMO.pdf).
- [Sources and evidence map](SOURCES.md).
- [Contribution statement](CONTRIBUTIONS.md): team details and agreement pending.
- [AI disclosure](AI_DISCLOSURE.md): observed Codex assistance recorded; earlier use needs team confirmation.
- [CAI submission checklist](CAI_P02_COMPARISON.md).

Presentation materials are outside the requested documentation work.

## Files and saved evidence

The public GitHub repository excludes local GPT-2 weight snapshots, installed frontend dependencies, build caches and the screen recording. The backend downloads GPT-2 Medium/Large on first use unless local model paths are configured; see `web/README.md`. Run `npm ci` in `web/frontend` before starting the GUI.

| Path | Purpose |
|---|---|
| `final.ipynb` | Actual research notebook, with saved outputs and optional extended studies |
| `dataset.json` | 50 core candidate prompts |
| `bonusv2.json` | 233 additional records and 25 paraphrase groups |
| `gui_results/artifacts/gpt2-medium/` | Medium core run `7ce5aadd26` and extended results |
| `gui_results/artifacts/gpt2-large/` | Large core run `251cfae376` and extended results |
| `gui_results/artifacts/comparison/model_comparison/7ce5aadd26_vs_1f9d4633f1/` | Separate 22-prompt paired tracing comparison |
| `gui_results/live_diagnostics/` | Five-fact live-GUI case study: per-fact JSON, CSV/Markdown tables and summary figure |
| `outputs/rome_multifact_medium_vs_large.csv` | Older three-fact-per-model editing comparison; fact sets differ |
| `web/frontend/public/advanced-research/` | Separate five-shared-fact, single-seed advanced study |
| `p02_tracing_core.py` | Shared live tracing implementation (probability and logit-difference metrics, top-1 check) |
| `scripts/extra_stats.py` | Post-hoc cluster bootstrap, equivalence (TOST) and top-1 robustness from the saved CSVs; writes `gui_results/artifacts/extra_stats/` |
| `web/` | FastAPI backend and Next.js dashboard |
| `P02_medical_localization_app.py` | Streamlit fallback |
| `weights/gpt2-medium/`, `weights/gpt2-large/` | Local model snapshots |

Each model folder includes averaged heatmaps for residual, MLP and attention outputs, Gaussian-versus-swap panels, example per-seed figures, filtering logs, configurations and result tables. The GUI manifest indexes the bundle. Raw Gaussian/swap NPZ grids are **not included locally**; restore the original experiment archive or regenerate them before attempting to recompute all figures.

## Added after the notebook (final.ipynb was not changed or rerun)

- **Metric check panel** (Trace a fact tab): the same traces scored by logit difference as well as probability, a competence badge (is the target the model's top-1 answer?), a table showing whether peaks move with the metric, and head attribution under both objectives with the share of the real gap each estimate covers. The foil token is automatic (strongest non-target prediction on the swap prompt) or user-set under Advanced settings; results depend on that choice.
- **Extra statistics tab** (Saved research): `python scripts/extra_stats.py` recomputes Gaussian-versus-swap peak shifts from the saved per-prompt CSVs, first checking that it reproduces the notebook's mean shifts. It adds template-cluster bootstrap intervals, equivalence margins of ±1 and ±2 layers, and a top-1-only repeat on the extended set. These are post-hoc and sit beside, not in place of, the notebook's tests.
- **Live edit** now uses the notebook edit's optimiser settings (25 steps, KL weight 0.05 over six dataset controls). It remains a single-prompt probe, not the notebook sweep.

## Reading the results

Core Gaussian seeds are 0–4; noise multiplier is 3; restoration radius is 2, meaning up to five layers per centre. Initial filtering requires a single-token target, matched swap, p_clean ≥ 0.05 and a 0.02 advantage over the swap. This is nontrivial probability, not a top-1 accuracy criterion. Final gates require both corruption baselines ≤ 0.5 × p_clean; the strict subset uses swap ≤ 0.1 × p_clean.

Medium main MLP mean peaks are 4.72/3.40 for Gaussian/swap; attention is 16.96/17.28. Strict Medium attention shifts +1.22 layers, interval [+0.61, +1.94], corrected p = 0.0219 within its three-component family. Peak-shift tests concern differences between corruption methods, not the existence of localisation. Absence of a detected shift does not prove equivalence.

The extension has 283 candidates including the core; do not sum overlapping sample counts. Extended controls select locations on seeds 0–2 and evaluate them on 3–4, on the same prompts. The advanced study's 120 edit trials are repeated conditions on five shared facts, not 120 independent facts. See the report for limitations and the separation of tracing from editing.

## Notebook execution

Open `final.ipynb` in Colab with a GPU runtime. Supply both JSON datasets, either through the notebook's upload prompts or in its configured `PROJECT_DIR`. On Colab the notebook uses `/content/drive/MyDrive/P02_project`; on Kaggle it uses its configured working directory. Inspect these paths before execution. Run the core first; later sections include expensive optional editing, extension and Large-model runs. The advanced section has its own setup and saved session history.

The notebook installer currently uses unpinned `pip install transformer-lens`. Its saved core output records:

| Package | Saved experiment version |
|---|---|
| torch | 2.11.0+cu130 |
| transformer-lens | 4.4.1 |
| transformers | 5.20.2 |
| numpy | 2.1.3 |
| pandas | 2.3.3 |
| scipy | 1.16.3 |
| matplotlib | 3.10.0 |

These are provenance, not a verified fresh-environment lockfile. The backend requirements specify a different environment. A clean Colab run with pinned compatible versions and a complete raw artifact archive remain reproducibility tasks; saved outputs alone do not certify Restart and Run All.

## Run the web app

From the project root, install the backend requirements in a suitable Python environment:

```powershell
python -m pip install -r web/backend/requirements.txt
$env:GPT2_MEDIUM_PATH = Join-Path $PWD 'weights/gpt2-medium'
$env:GPT2_LARGE_PATH = Join-Path $PWD 'weights/gpt2-large'
python -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd web/frontend
npm.cmd ci
npm.cmd run dev
```

Open `http://localhost:3000`. Use the saved-research views to inspect existing results without running new traces. The launcher `run.cmd` is also provided. See [web setup](web/README.md) for endpoints and configuration. Streamlit additionally requires `streamlit` and `matplotlib`.

Targets must encode as exactly one token, including a leading space when appropriate. The live API rejects multi-token answers. Head attribution preserves downstream gradients; it remains a first-order approximation. Old browser trace records are ignored after the fix; restart the backend and compute a new trace to obtain updated head rankings.

## Checks and document exports

```powershell
python -m unittest discover -s tests -v
cd web/frontend
node node_modules/typescript/bin/tsc --noEmit --incremental false
```

The focused regression tests (9, including logit-difference and foil checks) and TypeScript checks pass. The local Python environment emitted a NumPy/SciPy compatibility warning; use an isolated compatible environment for scientific reruns. The current lint command opens configuration rather than running an established lint check.

To regenerate the PDFs after editing Markdown, run `python scripts/build_submission_docs.py` from the project root. This uses ReportLab and Markdown and enforces six report pages and one memo page. No presentation is generated.
