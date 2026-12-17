"""Saved-run explorer for the CAI4106 P02 project.

This app does NOT run GPT-2. It is a guided browser over the experiment artifacts that
are committed in `gui_results/`: the filtered prompt set, the per-prompt peaks, the
heatmaps, the Gaussian-vs-swap comparison, the extended studies, the model-size
comparison and the ROME editing sweep.

For live causal tracing, run the real app locally:

    streamlit run P02_medical_localization_app.py     # Streamlit front-end
    .\\run.ps1                                          # FastAPI + Next.js UI

Both load GPT-2 in-process, which is why they are not hosted here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "gui_results" / "artifacts"
REPO = "https://github.com/jack10A/cai4106-xai-p02"

st.set_page_config(page_title="P02 — saved-run explorer", page_icon="🧠", layout="wide")

CSS = """
<style>
:root { --ink:#101828; --muted:#667085; --line:#e4e7ec; --brand:#5b3bd6; --soft:#f3f0ff; }
.block-container { padding-top: 2rem; max-width: 1200px; }
h1,h2,h3 { color: var(--ink); letter-spacing:-0.01em; }
.hero { border:1px solid var(--line); border-radius:18px; padding:22px 24px; background:#fff; }
.hero h1 { font-size:1.85rem; margin:0 0 6px 0; }
.hero p { color:var(--muted); margin:0; }
.badges { margin-top:14px; display:flex; gap:8px; flex-wrap:wrap; }
.badge { font-size:.75rem; font-weight:600; padding:4px 10px; border-radius:999px;
         background:var(--soft); color:var(--brand); border:1px solid #e0d8ff; }
.badge.grey { background:#f2f4f7; color:#475467; border-color:var(--line); }
.note { border:1px solid #ffe0b2; background:#fffbf2; color:#7a4a00; border-radius:12px;
        padding:12px 14px; font-size:.9rem; }
.card { border:1px solid var(--line); border-radius:14px; padding:14px 16px; background:#fff; }
.small { color:var(--muted); font-size:.85rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(ART / path)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_json(path: str):
    try:
        return json.loads((ART / path).read_text())
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_manifest():
    try:
        return json.loads((ART.parent / "manifest.json").read_text())
    except Exception:
        return {"artifacts": []}


MANIFEST = load_manifest()
FIGURES = {}
for item in MANIFEST.get("artifacts", []):
    if item.get("kind") == "figure":
        FIGURES[(item.get("section", ""), item.get("name", ""))] = ART / item["relative_path"]


def figure(section: str, name: str, caption: str = "", width: int | None = None):
    path = FIGURES.get((section, name))
    if path is None or not path.exists():
        st.caption(f"figure not found: {section}/{name}")
        return
    if width:
        st.image(str(path), caption=caption or name, width=width)
    else:
        st.image(str(path), caption=caption or name)


st.markdown(
    f"""
<div class="hero">
  <h1>Where does GPT-2 store a medical fact?</h1>
  <p>Causal tracing over GPT-2 Medium and Large: Gaussian subject corruption against a
  same-category subject swap, with restoration heatmaps, per-prompt peaks, extended controls
  and a ROME editing sweep. Explore the saved runs of the CAI4106 P02 project.</p>
  <div class="badges">
    <span class="badge">causal tracing</span>
    <span class="badge">gpt2-medium</span>
    <span class="badge">gpt2-large</span>
    <span class="badge">ROME editing</span>
    <span class="badge grey">replay of saved results</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="note" style="margin-top:14px">
<b>This page replays saved runs; it does not run the model.</b> Every number, table and heatmap
below was computed by the notebook and committed under <code>gui_results/</code>. Live tracing
needs GPT-2 in-process (about 1.5 GB for Medium, 3 GB for Large), so the real tool runs locally:
<code>streamlit run P02_medical_localization_app.py</code> or <code>.\\run.ps1</code> for the
FastAPI + Next.js UI. Code and reports: <a href="{REPO}" target="_blank">{REPO}</a>
</div>
""",
    unsafe_allow_html=True,
)

model = st.sidebar.radio("Model", ["gpt2-medium", "gpt2-large"], index=0)
st.sidebar.markdown("---")
st.sidebar.markdown("**Saved artifacts**")
st.sidebar.caption(
    "prompts_filtered.csv · peaks_per_prompt.csv · gauss_meta.csv · comparison_summary.json · "
    "summary_main.json · seed stability · extended studies · model comparison · ROME sweep"
)

run_cfg = load_json(f"{model}/run_config.json")
filter_log = load_json(f"{model}/filter_log.json")
comparison = load_json(f"{model}/comparison_summary.json")
summary_main = load_json(f"{model}/summary_main.json")
prompts = load_csv(f"{model}/prompts_filtered.csv")
peaks = load_csv(f"{model}/peaks_per_prompt.csv")
gauss_meta = load_csv(f"{model}/gauss_meta.csv")

c1, c2, c3, c4 = st.columns(4)
c1.metric("prompts kept", f"{len(prompts)}" if not prompts.empty else "—")
c2.metric("seeds per prompt", len(run_cfg.get("seeds", []) or []) or "—")
c3.metric("noise multiplier", run_cfg.get("noise_mult", "—"))
_wr = run_cfg.get("window_radius", "—")
if isinstance(_wr, dict):
    _vals = sorted(set(_wr.values()))
    _wr = f"±{_vals[0]}" if len(_vals) == 1 else f"±{_vals[0]}–{_vals[-1]}"
c4.metric("restoration window", _wr)

tabs = st.tabs(
    ["Prompt explorer", "Tracing figures", "Gaussian vs swap", "Extended studies", "Model size", "ROME editing", "Live diagnostics"]
)

# ------------------------------------------------------------------ prompts
with tabs[0]:
    st.markdown("### Pick a prompt from the filtered set")
    if prompts.empty:
        st.warning("prompts_filtered.csv not found for this model.")
    else:
        labels = [
            f"{i:02d} · {row.subject} → {row.target.strip()} ({row.category}, p_clean {row.p_clean:.2f})"
            for i, row in prompts.reset_index(drop=True).iterrows()
        ]
        choice = st.selectbox("Prompt", labels, index=0)
        idx = labels.index(choice)
        row = prompts.reset_index(drop=True).iloc[idx]

        left, right = st.columns([3, 2])
        with left:
            st.markdown(
                f"""
<div class="card">
<div class="small">prompt</div>
<div style="font-size:1.05rem;margin:4px 0 10px 0">{row.prompt}</div>
<div class="small">swap control</div>
<div style="font-size:1.05rem;margin:4px 0 10px 0">{row.swap_prompt}</div>
<div class="small">target token</div>
<div style="font-size:1.05rem;margin:4px 0 0 0"><code>{row.target.strip()}</code> (id {row.target_id})</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with right:
            m1, m2 = st.columns(2)
            m1.metric("p_clean", f"{row.p_clean:.3f}")
            m2.metric("p_swap", f"{row.p_swap:.4f}")
            st.caption(f"category {row.category} · {int(row.n_tokens)} tokens · subject span {int(row.subj_start)}–{int(row.subj_end)}")

        if not peaks.empty and idx < len(peaks):
            p = peaks.iloc[idx]
            table = pd.DataFrame(
                {
                    "component": ["resid_pre", "mlp_out", "attn_out"],
                    "Gaussian peak layer": [p.get("g_hook_resid_pre_peak"), p.get("g_hook_mlp_out_peak"), p.get("g_hook_attn_out_peak")],
                    "Swap peak layer": [p.get("s_hook_resid_pre_peak"), p.get("s_hook_mlp_out_peak"), p.get("s_hook_attn_out_peak")],
                    "Gaussian peak value": [p.get("g_hook_resid_pre_val"), p.get("g_hook_mlp_out_val"), p.get("g_hook_attn_out_val")],
                    "Swap peak value": [p.get("s_hook_resid_pre_val"), p.get("s_hook_mlp_out_val"), p.get("s_hook_attn_out_val")],
                }
            )
            st.markdown("#### Layers this prompt implicates")
            st.dataframe(table, width='stretch', hide_index=True)
            st.caption(
                "Peak layer per component, under Gaussian corruption and under the subject swap. "
                "Where the two disagree, the restoration peak moved with the corruption method."
            )
        else:
            st.info("No per-prompt peak row for this index.")

        pid = str(row.prompt_id)
        seed_figs = [f"heatmap_gauss_0_{pid}_seed{s}.png" for s in range(5)]
        have = [f for f in seed_figs if (model, f) in FIGURES]
        if have:
            st.markdown("#### Restoration heatmaps for this prompt")
            st.caption("Layers on one axis, token positions on the other; brighter means restoring that activation recovers the fact.")
            cols = st.columns(3)
            for i, name in enumerate(have):
                with cols[i % 3]:
                    figure(model, name, name.replace(".png", ""))
            mean_name = f"heatmap_gauss_0_{pid}_seedmean.png"
            swap_name = f"heatmap_swap_0_{pid}.png"
            c1, c2 = st.columns(2)
            with c1:
                figure(model, mean_name, "seed mean, Gaussian corruption")
            with c2:
                figure(model, swap_name, "subject swap control")
        else:
            st.caption(
                "Per-prompt heatmaps were saved for the demo prompt only; the averaged heatmaps for "
                "the whole set are in the Tracing figures tab."
            )

        st.markdown("#### Whole filtered set")
        st.dataframe(
            prompts[["prompt", "swap_subject", "target", "category", "p_clean", "p_swap"]].assign(
                p_clean=lambda d: d.p_clean.round(3), p_swap=lambda d: d.p_swap.round(4)
            ),
            width='stretch',
            hide_index=True,
        )
        st.download_button(
            "Download prompts_filtered.csv",
            (ART / f"{model}/prompts_filtered.csv").read_bytes(),
            file_name=f"{model}_prompts_filtered.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------ figures
with tabs[1]:
    st.markdown("### Tracing figures")
    st.caption("Averaged over the filtered prompt set. Role-aligned plots line the subject tokens up across prompts.")
    c1, c2 = st.columns(2)
    with c1:
        figure(model, f"role_aligned_hook_resid_pre_{'7ce5aadd26' if model == 'gpt2-medium' else '251cfae376'}.png", "residual stream, role-aligned")
        figure(model, "avg_heatmap_hook_resid_pre.png", "average heatmap, resid_pre")
    with c2:
        figure(model, f"role_aligned_hook_mlp_out_{'7ce5aadd26' if model == 'gpt2-medium' else '251cfae376'}.png", "MLP output, role-aligned")
        figure(model, "avg_heatmap_hook_mlp_out.png", "average heatmap, mlp_out")
    c3, c4 = st.columns(2)
    with c3:
        figure(model, f"role_aligned_hook_attn_out_{'7ce5aadd26' if model == 'gpt2-medium' else '251cfae376'}.png", "attention output, role-aligned")
    with c4:
        figure(model, "avg_heatmap_hook_attn_out.png", "average heatmap, attn_out")
    st.markdown("#### Restoration curves with intervals")
    figure(model, "curves_with_ci.png", "mean restoration by layer, with confidence intervals")
    st.markdown("#### Side by side: Gaussian vs swap")
    s1, s2, s3 = st.columns(3)
    with s1:
        figure(model, "sidebyside_hook_resid_pre.png", "resid_pre")
    with s2:
        figure(model, "sidebyside_hook_mlp_out.png", "mlp_out")
    with s3:
        figure(model, "sidebyside_hook_attn_out.png", "attn_out")

# ------------------------------------------------------------------ comparison
with tabs[2]:
    st.markdown("### Gaussian corruption vs same-category swap")
    if comparison:
        rows = []
        for hook, d in comparison.items():
            rows.append(
                {
                    "component": hook.replace("hook_", ""),
                    "Gaussian peak": d.get("gauss_peak"),
                    "Swap peak": d.get("swap_peak"),
                    "shift (layers)": d.get("shift"),
                    "95% CI": f"[{d.get('shift_ci', [None, None])[0]}, {d.get('shift_ci', [None, None])[1]}]",
                    "top-5 Jaccard": round(d.get("jaccard_top5", 0), 3),
                    "Wilcoxon p": round(d.get("wilcoxon_p", 0), 4),
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(df, width='stretch', hide_index=True)
        st.caption(
            "Peak-shift tests compare the two corruption methods. A shift is evidence that the "
            "peak depends on the intervention, not proof of a storage site."
        )
        st.markdown("#### Strict swap subset")
        strict = load_json(f"{model}/summary_strict_swap_0.1.json")
        if strict:
            st.write(
                {
                    "prompts in strict subset": strict.get("n_prompts"),
                    "resid_pre mean peak": strict.get("hook_resid_pre", {}).get("gauss_mean_peak") if isinstance(strict.get("hook_resid_pre"), dict) else None,
                }
            )
            st.json(strict, expanded=False)
    else:
        st.warning("comparison_summary.json not found.")

# ------------------------------------------------------------------ extended
with tabs[3]:
    st.markdown("### Extended studies")
    st.caption("Category, paraphrase, noise and random-baseline controls, run on the extended prompt set.")
    e1, e2 = st.columns(2)
    with e1:
        figure(f"{model}/ext", "category_curves.png", "restoration by category")
        figure(f"{model}/ext", "paraphrase_peaks.png", "peak layers across paraphrase groups")
    with e2:
        figure(f"{model}/ext", "noise_sweep.png", "noise multiplier sweep")
        figure(f"{model}/ext", "baseline_random_layer_position.png", "random layer / position baseline")
    st.markdown("#### Tables")
    for name in ["noise_sweep_summary.csv", "paraphrase_summary.csv", "baseline_peak_agreement.csv"]:
        df = load_csv(f"{model}/ext/{name}")
        if not df.empty:
            st.markdown(f"**{name}**")
            st.dataframe(df.head(40), width='stretch', hide_index=True)

# ------------------------------------------------------------------ model size
with tabs[4]:
    st.markdown("### Medium vs Large")
    comp_dir = "comparison/model_comparison/7ce5aadd26_vs_1f9d4633f1"
    c1, c2, c3 = st.columns(3)
    with c1:
        figure(comp_dir, "model_size_peak_shift_forest.png", "peak shift by model size")
    with c2:
        figure(comp_dir, "model_size_prompt_peak_agreement.png", "per-prompt peak agreement")
    with c3:
        figure(comp_dir, "model_size_relative_depth.png", "peaks in relative depth")
    ms = load_json(f"{comp_dir}/model_size_summary.json")
    if ms:
        st.json(ms, expanded=False)

# ------------------------------------------------------------------ rome
with tabs[5]:
    st.markdown("### ROME editing sweep")
    st.caption("Does the traced layer make a better edit target than a middle or random layer?")
    sweep = load_csv(f"{model}/rome_edit_layer_sweep_{'7ce5aadd26' if model == 'gpt2-medium' else '251cfae376'}.csv")
    if not sweep.empty:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**target gain by layer** (bar height = gain, line = locality KL)")
            st.bar_chart(sweep.set_index("layer")["target_gain"])
            st.line_chart(sweep.set_index("layer")["mean_locality_kl"])
        with c2:
            st.dataframe(sweep.head(30), width='stretch', hide_index=True)
        traced = sweep[sweep.get("is_traced_mlp_peak") == True]  # noqa: E712
        if not traced.empty:
            t = traced.iloc[0]
            st.success(
                f"Traced MLP peak layer {int(t.layer)}: target gain {t.target_gain:.3f}, "
                f"locality KL {t.mean_locality_kl:.5f}."
            )
    figure(model, f"rome_trace_vs_edit_{'7ce5aadd26' if model == 'gpt2-medium' else '251cfae376'}.png", "tracing peak vs edit result")
    figure(model, "rome_multifact_medium_vs_large.png", "multi-fact editing, Medium vs Large")

# ------------------------------------------------------------------ live
with tabs[6]:
    st.markdown("### Five-fact live diagnostics")
    st.caption("A small live run recorded through the GUI: five facts, GPT-2 Medium, seed 0.")
    live = pd.read_csv(ART.parent / "live_diagnostics" / "summary.csv")
    st.dataframe(live, width='stretch', hide_index=True)
    st.image(str(ART.parent / "live_diagnostics" / "five_fact_diagnostics.png"), caption="five-fact diagnostics")
    st.markdown(
        (ART.parent / "live_diagnostics" / "summary.md").read_text()[:4000]
        if (ART.parent / "live_diagnostics" / "summary.md").exists()
        else ""
    )

st.markdown("---")
st.markdown(
    f'<div class="small">Replaying saved artifacts from <a href="{REPO}" target="_blank">{REPO}</a>. '
    "Live tracing: <code>streamlit run P02_medical_localization_app.py</code> locally.</div>",
    unsafe_allow_html=True,
)
