# P02 sources and evidence map

This list identifies sources used in the report and visible implementation. Add any earlier sources or copied/adapted code known to the team before submission. Report citation numbers correspond to its references.

## Research and models

| Report citation | Source | Use |
|---|---|---|
| 1 | Supplied CAI4106 P02 Student Guide PDF | Research question, method and submission requirements |
| 2 | [Meng et al., 2022](https://arxiv.org/abs/2202.05262), [ROME code](https://github.com/kmeng01/rome) | Causal tracing and rank-one editing design; project implementation is an adaptation |
| 3 | [Zhang and Nanda, 2024](https://arxiv.org/abs/2309.16042) | Sensitivity to corruption and metric choices |
| 4 | [Hase et al., 2023](https://arxiv.org/abs/2301.04213) | Why localisation does not establish editability |
| 5 | [OpenAI GPT-2](https://github.com/openai/gpt-2), [Medium snapshot](https://huggingface.co/openai-community/gpt2-medium), [Large snapshot](https://huggingface.co/openai-community/gpt2-large) | Model architecture and weights |
| 6 | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | Bridge loading, activation caches and intervention hooks |
| 7 | `dataset.json`, `bonusv2.json` | Local project inputs generated with ChatGPT as reported by Jack; team source review reported, exact original references unspecified |

## Medical fact reference examples

Jack reports that the team reviewed the generated facts against sources, but did not identify the original references. The pages below are independent references checked while preparing this document on 9 December 2026. They support representative examples only; they do not certify every dataset entry or establish which pages the team originally used.

| Example in dataset | Independent reference |
|---|---|
| Hepatitis → liver | [MedlinePlus: Hepatitis](https://medlineplus.gov/ency/article/001154.htm) |
| Pneumonia → lungs | [MedlinePlus: Pneumonia](https://medlineplus.gov/pneumonia.html) |
| Gastritis → stomach | [MedlinePlus: Gastritis](https://medlineplus.gov/ency/article/001150.htm) |
| Aspirin → pain | [MedlinePlus: Aspirin](https://medlineplus.gov/druginfo/meds/a682878.html) |
| Metformin → type 2 diabetes | [MedlinePlus: Metformin](https://medlineplus.gov/druginfo/meds/a696005.html) |
| Malaria → mosquitoes | [WHO: Malaria](https://www.who.int/news-room/questions-and-answers/item/malaria) |

## Software

Report citation 8 covers the computation and interface stack. The notebook's saved version output describes the research environment; `web/backend/requirements.txt` and `web/frontend/package-lock.json` describe separate app dependencies.

| Software | Role |
|---|---|
| [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers) | Model inference, differentiation and tokenisation |
| [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [SciPy](https://github.com/scipy/scipy) | Arrays, result tables and statistical tests |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | Saved experimental figures |
| [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [Pydantic](https://github.com/pydantic/pydantic) | Backend endpoints, serving and request validation |
| [Next.js](https://github.com/vercel/next.js), [React](https://github.com/facebook/react), [TypeScript](https://github.com/microsoft/TypeScript) | Web interface |
| [Plotly.js](https://github.com/plotly/plotly.js), [react-plotly.js](https://github.com/plotly/react-plotly.js) | Interactive plots |
| [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss), [PostCSS](https://github.com/postcss/postcss), [Autoprefixer](https://github.com/postcss/autoprefixer) | Styling toolchain |
| [Streamlit](https://github.com/streamlit/streamlit) | Fallback UI |
| [ReportLab](https://www.reportlab.com/opensource/), [Python-Markdown](https://github.com/Python-Markdown/markdown), [pypdf](https://github.com/py-pdf/pypdf) | Markdown to PDF rendering and page-count verification; no model results generated |

## Evidence map

All paths below are relative to the project root. Under `gui_results/artifacts/`, use both `gpt2-medium` and `gpt2-large` where indicated.

| Claim or output | Inspectable evidence |
|---|---|
| Candidate counts and initial exclusions | `dataset.json`, `bonusv2.json`, model `filter_log.json`, `ext/filter_log_ext.json` |
| Main and strict counts and settings | Model `run_config.json`, `summary_main.json`, `summary_strict_swap_0.1.json` |
| Core means, shifts and tests | Model `peaks_per_prompt.csv` and summary JSONs |
| Extended population and category counts | Model `ext/meta_ext.csv`, `ext/category_summary.csv` |
| Held-out-seed controls | Model `ext/baseline_restoration_per_prompt.csv`, `ext/baseline_restoration_summary.csv`; notebook baseline cell |
| Paraphrase and noise sensitivity | Model `ext/paraphrase_summary.csv`, `ext/noise_sweep_summary.csv` |
| Required component heatmaps and side-by-side panels | Model `avg_heatmap_hook_*.png`, `role_aligned_hook_*.png`, `sidebyside_hook_*.png`, example `heatmap_*.png` |
| Paired 22-prompt model comparison | `gui_results/artifacts/comparison/model_comparison/7ce5aadd26_vs_1f9d4633f1/` |
| Three-fact-per-model editing comparison | `outputs/rome_multifact_medium_vs_large.csv`; fact sets differ between models |
| Separate advanced experiment | `web/frontend/public/advanced-research/observations.csv`, coverage, edit tables and configurations |
| Live five-fact GUI diagnostics | `gui_results/live_diagnostics/` (`summary.md`, `summary.csv`, `summary.json`, `five_fact_diagnostics.png`) |
| Restore-all reference check and saved package versions | Saved output cells in `final.ipynb` |

Raw per-seed NPZ grids are absent locally. The visible source and summaries permit inspection of methods and many reported values, but not complete recomputation of every figure without retrieving or regenerating the raw cache. Dataset records are model-behaviour probes; this source list does not certify their medical accuracy.
