# Recommendation on investigating a medical fact in GPT-2

**To:** Engineering lead, medical-AI startup

**From:** CAI4106 P02 team, AAST University | **Date:** 5 December 2026  
**Course:** Explainable AI | **Instructor:** Dr Wessam Askar | **TA:** Ali Tarek

**Decision:** Use causal tracing to shortlist locations for controlled edit experiments. Do not choose or deploy a correction solely because a heatmap has a strong peak.

## Where to start

For GPT-2 Medium, investigate **MLP centre layers approximately 2–8 at subject positions**, with **attention around layers 16–20 at the final token** as a complementary dependency check. These are zero-based, practical search ranges inferred from the results, not confidence intervals or guaranteed editing locations. Each plotted centre restores up to five layers. Re-trace the specific fact before selecting an intervention.

## Evidence and confidence

The project includes 50 core candidates and an extension of 283 candidates, including the core. After competence, matching and corruption gates, the core retains 25 Medium and 26 Large prompts; the extension retains **99 Medium and 119 Large prompts**. These overlapping sets are not additive. Gaussian tracing uses five seeds and is compared with same-category subject replacement.

In the Medium core, mean MLP peaks are 4.72 under Gaussian noise and 3.40 under swapping; attention peaks are 16.96 and 17.28. Broad recovery profiles are similar, but exact locations are not invariant. On the stricter 18-prompt subset, attention shifts **+1.22 layers**, with 95% interval **[+0.61, +1.94]** and p = **0.0219** after the stored three-component correction. That correction does not cover every exploratory analysis.

In the Medium extension, MLP locations selected with three noise seeds recover **0.498** of the clean-to-corrupt probability gap on two other seeds, compared with **0.108** for a random layer at the selected position. This supports useful localisation under the intervention; it does not identify a unique storage site. The held-out seeds use the same prompts, not unseen facts.

A live five-fact check inside the GUI (GPT-2 Medium, CPU, one seed, template rewrites) reproduced the same broad pattern without a shared layer: MLP peaks fell in layers 2–6, four of five attention peaks in layers 17–21, and residual peaks scattered from 2 to 21. Wording stability was only moderate — mean top-five-layer overlap was 0.62 for MLP, 0.58 for attention and 0.55 for residual — and the strongest head explained only 1–3.5% of the gap on three facts. Two facts exposed diagnostic limits: near-total corruption and a failed attribution approximation. Treat head-level maps as secondary.

## Conditions before accepting an edit

Compare candidate MLP layers with alternatives, measure transfer to unseen paraphrases, and measure changes on unrelated prompts. The small editing studies do not establish that tracing always selects the best layer. Counterfactual answers are method probes, not proposed medical corrections.

Confidence is greater in the broad early-MLP/later-attention pattern than in one exact layer. Competence filtering requires nontrivial answer probability, not top-1 accuracy; selected prompts are not representative of all medical knowledge. The experiment measures model behaviour, not medical correctness or readiness for clinical use.

**Evidence:** `REPORT.pdf`, Sections 2–5; core summaries and extended restoration controls under `gui_results/artifacts/`, plus the five-fact live check under `gui_results/live_diagnostics/`. The report cites ROME, activation-patching best practices, and research distinguishing localisation from editability.
