"""P02 — User-facing Streamlit front-end for GPT-2 medical-fact localization.

Legacy fallback UI. The primary interface is the Next.js + FastAPI app in
``web/``. This Streamlit app calls the same shared tracing core
(``p02_tracing_core``), so it inherits the same corruption recipe, seed
averaging, and restoration reference check.

Run (after `pip install streamlit`):
    streamlit run P02_medical_localization_app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from p02_tracing_core import (
    COMPS,
    DEFAULT_NOISE_MULT,
    DEFAULT_WINDOW,
    MAX_SEEDS,
    run_full_trace,
    validate_inputs,
)

st.set_page_config(page_title="P02 — GPT-2 Medical Fact Localization", layout="wide")

st.title("P02: Where does GPT-2 store a medical fact?")
st.caption(
    "Causal tracing of a medical fact via Gaussian corruption + single-position "
    "restoration, with a subject-swap control."
)

with st.sidebar:
    st.header("Fact input")
    subject = st.text_input("Subject (medical entity)", "Hepatitis")
    continuation = st.text_input("Continuation", " is an inflammation of the")
    target = st.text_input("Target (expected answer token)", " liver")
    swap_subject = st.text_input(
        "Swap subject (same category / same token length)", "Glaucoma"
    )
    noise_mult = st.slider("NOISE_MULT", 0.5, 8.0, DEFAULT_NOISE_MULT, step=0.5)
    window = st.slider("WINDOW (layer radius)", 0, 5, DEFAULT_WINDOW)
    seed = st.slider("Seed", 0, 9, 0, step=1)
    seed_count = st.slider("Seeds to average", 1, MAX_SEEDS, 1, step=1)
    st.caption("Averaging more seeds is slower but gives a seed-averaged heatmap.")

st.subheader("Run")
run_clicked = st.button("Run tracing")

if not run_clicked:
    st.info("Set the fact above and press **Run tracing**.")

if run_clicked:
    prompt = subject + continuation
    swap_prompt = swap_subject + continuation

    info = validate_inputs(subject, continuation, target, swap_subject)
    if info["target_token_count"] != 1:
        st.error("Target must encode as exactly one token. Choose a single-token answer, including its leading space.")
        st.stop()
    if not info["same_length"]:
        st.error(
            f"Swap prompt token length mismatch: prompt has {info['prompt_token_count']} "
            f"tokens, swap prompt has {info['swap_prompt_token_count']} tokens. "
            "Use a swap subject with the same tokenized length."
        )
        st.stop()

    st.write(f"**Prompt:** `{prompt}`")
    st.write(f"**Swap prompt:** `{swap_prompt}` | **Target:** `{target}`")
    st.caption(
        f"Subject tokens: {info['subject_token_count']} | "
        f"Swap tokens: {info['swap_subject_token_count']} | same length ✅"
    )

    seeds = list(range(seed, seed + seed_count))
    with st.spinner(f"Running Gaussian + swap tracing over seeds {seeds}…"):
        res = run_full_trace(
            subject=subject,
            continuation=continuation,
            target=target,
            swap_subject=swap_subject,
            noise_mult=noise_mult,
            window=window,
            seed=seed,
            seeds=seeds,
        )

    m = res["metrics"]
    st.write(
        f"Gaussian: p_clean={m['p_clean']:.4f} | p_corrupt={m['p_corrupt']:.4f} "
        f"(±{m['p_corrupt_std']:.4f} across seeds) | ratio={m['corrupt_ratio']:.4f}"
    )
    st.write(f"Swap: p_clean={m['p_clean_swap']:.4f} | p_swap={m['p_swap']:.4f}")

    for mode in ("gaussian", "swap"):
        ref = res["reference"][mode]
        label = "Gaussian" if mode == "gaussian" else "Swap"
        if ref["passed"]:
            st.success(
                f"{label} restoration check passed: restore-all p={ref['p_restore_all']:.6f} "
                f"≈ clean {ref['p_clean']:.6f} (|Δ|={ref['abs_diff']:.1e})."
            )
        else:
            st.error(
                f"{label} restoration check FAILED: restore-all p={ref['p_restore_all']:.6f} "
                f"vs clean {ref['p_clean']:.6f}."
            )

    st.subheader("Strongest recovery")
    for mode in ("gaussian", "swap"):
        p = res["peaks"][mode]
        st.write(
            f"**{mode.capitalize()}**: {p['component']} · layer {p['layer']} · "
            f"token {p['token_pos']} (`{res['tokens']['labels'][p['token_pos']]}`) · "
            f"restored p={p['restored_p']:.4f} · recovery {p['recovery_pct']:.1f}%"
        )

    tokens = res["tokens"]["labels"]
    for mode in ("gaussian", "swap"):
        for comp in COMPS:
            grid = np.array(res["grids"][mode][comp], dtype=float)
            fig, ax = plt.subplots(1, 1, figsize=(9, 4))
            im = ax.imshow(grid, aspect="auto", origin="lower", cmap="Purples", vmin=0, vmax=1)
            ax.set_title(f"{comp} — {mode} (seed-averaged)")
            ax.set_xlabel("token position")
            ax.set_ylabel("layer")
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels([t.replace(" ", "") for t in tokens], rotation=45, ha="right")
            fig.colorbar(im, ax=ax)
            st.pyplot(fig)
            plt.close(fig)
