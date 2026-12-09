# Live five-fact diagnostic check

Supplementary evidence for the report's *Live five-fact diagnostic check*
section. These runs exercise the interactive GUI diagnostics outside the saved
five-seed notebook study.

## Setup

- Model: GPT-2 Medium (`gpt2-medium`), CPU.
- Corruption: Gaussian noise on subject embeddings, multiplier 3.
- Restoration window: radius 2 (up to five layers).
- Seed: 0 for every fact and every paraphrase.
- Run date: 4 December 2026.
- Backend: FastAPI `/api/trace` and `/api/paraphrase-test`; results captured
  through the same code paths the GUI calls.

Five facts were chosen before the run across four categories:

| Fact | Category | Target | Swap subject |
|---|---|---|---|
| Hepatitis | dis_organ | ` liver` | Glaucoma |
| Arthritis | dis_organ | ` joints` | Colitis |
| Aspirin | drug | ` pain` | Penicillin |
| Malaria | dis_fact | ` mosquitoes` | Rabies |
| The heart | organ | ` blood` | The liver |

Each fact also has two template rewrites of its continuation, for example
`refers to an inflammation of the` and `involves inflammation of the`. These
are hand-written templates, not validated paraphrases, so the paraphrase
results are a wording-sensitivity probe rather than a generalisation test.

## Files

- `summary.json` - full per-fact summaries: probabilities, per-component
  peaks, lens crossing, ablation losses, knockout curve, top heads and
  paraphrase comparison.
- `summary.csv` - one row per fact with the compact fields.
- `summary.md` - human-readable tables and diagnostic flags.
- `five_fact_diagnostics.png` - peak layers and paraphrase Jaccard per fact.

## Diagnostic flags

- **Aspirin:** summed head attribution is 3.7 times the clean-to-corrupt gap,
  so the first-order attribution approximation is unreliable for this fact.
  Its `28.4%` top-head share should not be interpreted as a head effect.
- **The heart:** corruption leaves `p = 0.0002`; attention knockout is
  non-monotonic (99% of the gap at layer 4, 0% at layer 5). Attention, lens and
  head entries for this fact are diagnostic failures, not localisation
  evidence.

The other three facts have attribution sums between 0.10 and 0.45 of the gap.
Top-head shares there are 1.1-3.5%, i.e. no single head carries much of the
effect at this approximation.

## Re-running

The driver is `.tmp/validation-5facts/run_validation.py` in the working copy
and calls the backend at `http://127.0.0.1:8000`. It caches each fact's trace
and paraphrase response and writes `summary.json`. `make_summary.py`,
`make_figure.py` and `make_report_block.py` regenerate the tables and figure.
The `.tmp` directory is scratch space and is not part of the submission.
