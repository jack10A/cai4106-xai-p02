"""Post-hoc statistics on the saved P02 results. Reads CSVs only; reruns nothing.

Adds three things the notebook did not compute:

1. Cluster-aware intervals. Prompts that share a template (same continuation)
   or a fact are not independent, so the mean Gaussian-to-swap peak shift is
   also bootstrapped over *clusters* instead of single prompts.
2. Equivalence (TOST). Instead of only "no significant shift", test whether the
   mean shift is inside +-margin layers. Reported for margins of 1 and 2 layers
   (2 = the restoration window radius, below which peak layers cannot be
   resolved). The margin is a judgment call, so both are shown.
3. Top-1 robustness. The extended set carries ``is_top1``; the shift analysis
   is repeated on prompts the model answers correctly (target ranked first).

Inputs : gui_results/artifacts/<model>/peaks_per_prompt.csv, prompts_filtered.csv,
         <model>/ext/peaks_per_prompt_ext.csv, prompts_filtered_ext.csv
Outputs: gui_results/artifacts/extra_stats/extra_stats.json and extra_stats_table.csv

Run:  python scripts/extra_stats.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "gui_results" / "artifacts"
OUT_DIR = ART / "extra_stats"
MODELS = ("gpt2-medium", "gpt2-large")
COMPS = ("hook_resid_pre", "hook_mlp_out", "hook_attn_out")
MARGINS = (1.0, 2.0)          # layers
N_BOOT = 10_000
SEED = 20261204
MIN_CLUSTERS = 10             # fewer clusters than this: interval is indicative only
# Means printed by the saved notebook (cell 23 and its Large counterpart), used
# to prove that these CSVs are joined correctly before anything new is computed.
NOTEBOOK_MEAN_SHIFT = {
    ("gpt2-medium", "hook_resid_pre"): 0.80, ("gpt2-medium", "hook_mlp_out"): -1.32,
    ("gpt2-medium", "hook_attn_out"): 0.32, ("gpt2-large", "hook_resid_pre"): 0.96,
    ("gpt2-large", "hook_mlp_out"): -0.81, ("gpt2-large", "hook_attn_out"): 2.35,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def template_of(prompt: str, subject: str) -> str:
    return prompt[len(subject):].strip() if prompt.startswith(subject) else prompt


def cluster_bootstrap(d: np.ndarray, clusters: np.ndarray, rng, level=0.95):
    """Percentile CI of the mean of ``d`` resampling whole clusters."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(float)
    k = len(uniq)
    pick = rng.integers(0, k, size=(N_BOOT, k))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi), int(k)


def prompt_tost(d: np.ndarray, margin: float) -> float:
    """Paired-t two one-sided tests of |mean shift| < margin (prompt level)."""
    n = len(d)
    if n < 3:
        return float("nan")
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_lower = 1 - st.t.cdf((d.mean() + margin) / se, n - 1)   # H0: mean <= -margin
    p_upper = st.t.cdf((d.mean() - margin) / se, n - 1)       # H0: mean >= +margin
    return float(max(p_lower, p_upper))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def load_core(model: str) -> pd.DataFrame:
    peaks = pd.read_csv(ART / model / "peaks_per_prompt.csv")
    filt = pd.read_csv(ART / model / "prompts_filtered.csv")
    df = peaks.merge(filt[["prompt", "subject", "category", "p_clean", "p_swap"]],
                     left_on="idx", right_index=True, validate="one_to_one")
    df["template"] = [template_of(p, s) for p, s in zip(df.prompt, df.subject)]
    df["fact"] = df.subject
    df["strict"] = df.p_swap <= 0.1 * df.p_clean
    return df


def load_ext(model: str) -> pd.DataFrame:
    peaks = pd.read_csv(ART / model / "ext" / "peaks_per_prompt_ext.csv")
    filt = pd.read_csv(ART / model / "ext" / "prompts_filtered_ext.csv")
    df = peaks.merge(filt[["prompt", "subject", "p_clean", "p_swap", "is_top1"]],
                     left_on="idx", right_index=True, validate="one_to_one")
    df["template"] = [template_of(p, s) for p, s in zip(df.prompt, df.subject)]
    return df


def analyse(df: pd.DataFrame, model: str, dataset: str, rng) -> list[dict]:
    rows = []
    schemes = {"prompt": np.arange(len(df)), "template": df.template.to_numpy(),
               "category": df.category.to_numpy()}
    if "fact_id" in df.columns:
        schemes["fact"] = df.fact_id.to_numpy()
    for comp in COMPS:
        d = (df[f"s_{comp}_peak"] - df[f"g_{comp}_peak"]).to_numpy(float)
        row = {"model": model, "dataset": dataset, "component": comp, "n_prompts": int(len(d)),
               "mean_shift_layers": float(d.mean()), "sd_shift": float(d.std(ddof=1))}
        for name, labels in schemes.items():
            lo, hi, k = cluster_bootstrap(d, labels, rng, 0.95)
            row[f"ci95_{name}"] = [lo, hi]
            row[f"n_clusters_{name}"] = k
            row[f"ci95_{name}_reliable"] = bool(k >= MIN_CLUSTERS)
        lo90, hi90, _ = cluster_bootstrap(d, schemes["template"], rng, 0.90)
        row["ci90_template"] = [lo90, hi90]
        for m in MARGINS:
            row[f"tost_p_prompt_margin{m:g}"] = prompt_tost(d, m)
            row[f"equivalent_ci90_template_margin{m:g}"] = bool(-m < lo90 and hi90 < m)
        rows.append(row)
    for m in MARGINS:   # Holm across the three components within this model/dataset
        adj = holm([r[f"tost_p_prompt_margin{m:g}"] for r in rows])
        for r, a in zip(rows, adj):
            r[f"tost_p_prompt_margin{m:g}_holm"] = a
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    results, inputs, checks = [], {}, []
    top1_info = {}
    for model in MODELS:
        core, ext = load_core(model), load_ext(model)
        for f in ("peaks_per_prompt.csv", "prompts_filtered.csv",
                  "ext/peaks_per_prompt_ext.csv", "ext/prompts_filtered_ext.csv"):
            inputs[f"{model}/{f}"] = sha256(ART / model / f)

        # Prove the join reproduces the notebook before trusting anything new.
        for comp in COMPS:
            got = float((core[f"s_{comp}_peak"] - core[f"g_{comp}_peak"]).mean())
            want = NOTEBOOK_MEAN_SHIFT[(model, comp)]
            checks.append({"model": model, "component": comp, "recomputed": round(got, 3),
                           "notebook": want, "ok": bool(abs(got - want) < 0.015)})
        if not all(c["ok"] for c in checks if c["model"] == model):
            raise SystemExit(f"{model}: recomputed mean shifts do not match the notebook; stopping.")

        datasets = {"core_main": core, "core_strict": core[core.strict],
                    "extended_main": ext, "extended_top1_only": ext[ext.is_top1.astype(bool)]}
        for name, df in datasets.items():
            results.extend(analyse(df.reset_index(drop=True), model, name, rng))
        top1_info[model] = {
            "extended_main_n": int(len(ext)),
            "extended_main_top1_n": int(ext.is_top1.astype(bool).sum()),
            "extended_main_top1_share": float(ext.is_top1.astype(bool).mean()),
        }

    payload = {
        "title": "Post-hoc statistics on saved peak layers (cluster bootstrap, equivalence, top-1)",
        "generated_by": "scripts/extra_stats.py",
        "reruns_experiments": False,
        "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "interval": "percentile",
                      "min_clusters_for_reliable_interval": MIN_CLUSTERS},
        "equivalence": {
            "margins_layers": list(MARGINS),
            "definition": "Mean Gaussian-to-swap peak shift lies inside +-margin layers.",
            "tests": ("tost_p_prompt_*: paired-t TOST treating prompts as independent (Holm over three "
                      "components). equivalent_ci90_template_*: the 90% template-cluster bootstrap interval "
                      "lies inside the margin, equivalent to TOST at alpha = 0.05 under clustering."),
            "margin_note": ("Margins are a judgment call. 2 layers equals the restoration window radius, "
                            "so smaller shifts cannot be resolved by this design. Peak layers are integers, "
                            "so the t-based p-values are approximate."),
        },
        "clusters": {
            "prompt": "each prompt alone (reproduces the notebook's assumption)",
            "template": "prompts sharing the same continuation text after the subject",
            "category": "medical category (few clusters: treat as indicative only)",
            "fact": "fact_id in the extended set (paraphrase groups)",
        },
        "notebook_reproduction_check": checks,
        "top1": top1_info,
        "inputs_sha256_16": inputs,
        "results": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "extra_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    flat = []
    for r in results:
        flat.append({
            "model": r["model"], "dataset": r["dataset"], "component": r["component"],
            "n_prompts": r["n_prompts"], "mean_shift_layers": round(r["mean_shift_layers"], 3),
            "ci95_prompt": "[%.2f, %.2f]" % tuple(r["ci95_prompt"]),
            "ci95_template": "[%.2f, %.2f]" % tuple(r["ci95_template"]),
            "n_template_clusters": r["n_clusters_template"],
            "ci95_category": "[%.2f, %.2f]" % tuple(r["ci95_category"]),
            "equivalent_within_1_layer": r["equivalent_ci90_template_margin1"],
            "equivalent_within_2_layers": r["equivalent_ci90_template_margin2"],
            "tost_p_margin2_holm": round(r["tost_p_prompt_margin2_holm"], 4),
        })
    pd.DataFrame(flat).to_csv(OUT_DIR / "extra_stats_table.csv", index=False)
    print(f"Wrote {OUT_DIR / 'extra_stats.json'} and extra_stats_table.csv "
          f"({len(results)} rows). Notebook reproduction check passed for all components.")


if __name__ == "__main__":
    main()
