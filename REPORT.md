# Causal localisation of medical facts in GPT-2

AAST University | CAI4106 Explainable AI | Project P02 | 9 December 2026  
Jack Ashraf (231006166), Emy Bassem (231005748), Basel Tamer (231006959), Ganah Tamer (231015206), Rana Saeid (231006205)  
Instructor: Dr Wessam Askar | Teaching assistant: Ali Tarek

## 1. Problem, decision and research question

A medical-AI startup wants to correct an outdated association without retraining its language model. Its first decision is which internal locations deserve testing, and how much confidence to place in a localisation map. We ask: **which layers and token positions influence medical-fact completion in GPT-2, and how does the answer change under Gaussian subject corruption versus subject replacement?** The course guide specifies this as the key-evidence experiment [1].

The saved experiments show earlier MLP recovery at subject positions and later attention recovery at the prediction position. Broad profiles can agree while exact peaks move. We recommend using these maps to shortlist interventions, followed by direct editing and generalisation tests. A recovery peak does not establish a unique storage site or a safe editing location.

### Background and related work

ROME combines causal tracing with rank-one weight editing to investigate factual associations [2]. Zhang and Nanda show that corruption and metric choices can change activation-patching conclusions [3]; this motivates our Gaussian-versus-swap comparison. Hase et al. show that causal localisation need not predict the best layer to edit [4]; our editing studies are therefore evaluated separately. GPT-2 Medium and Large provide the models [5], loaded through TransformerLens [6].

### Data and analysis populations

The core file contains 50 candidate prompts. The extension combines them with 233 additional records, producing 283 candidates after the notebook's deduplication. A separate set contains 25 paraphrase groups [7]. These are templated medical statements, not patient records. Jack reports that ChatGPT generated both datasets, the team checked medical facts against sources, and the project pitch was approved. Exact review sources, item-level checks and approval record were not supplied; representative independent references appear in `SOURCES.md`.

| Population | Candidates | Medium retained | Large retained |
|---|---:|---:|---:|
| Core after competence and swap matching | 50 | 30 | 32 |
| Core after corruption gates | Same 50 | 25 | 26 |
| Core strict swap subset | Within core main | 18 | 20 |
| Extended after competence and matching | 283 | 139 | 171 |
| Extended after corruption gates | Same 283 | 99 | 119 |

The extension exceeds the guide's approximate 50-prompt target, although the core alone does not. These populations overlap and must not be added together. The models' retained sets also differ; a separate paired tracing comparison uses 22 common prompts. Counts denote prompt records, not necessarily independent medical concepts.

Examples include “Hepatitis is an inflammation of the” → “ liver”, “The heart pumps” → “ blood”, and “Pneumonia is an infection of the” → “ lungs”. Leading spaces are part of target tokenisation. The competence gate requires target probability at least 0.05 and a 0.02 advantage over the selected swap; it does not require the target to rank first.

<!-- PAGEBREAK -->

## 2. Method and implementation checks

GPT-2 Medium has 24 layers and Large has 36; indices are zero-based. TransformerBridge is loaded with compatibility mode. PyTorch and Transformers support computation; NumPy, pandas, SciPy and Matplotlib support analysis [6, 8].

**Corruption.** Noise affects subject embeddings, excluding BOS, with standard deviation three times the embedding-matrix standard deviation. Gaussian runs use seeds 0–4. Swap candidates share category and tokenised subject length; full-prompt length is also checked. The median candidate by target probability is selected, rather than the most destructive one. Initial retention requires a single-token target and the competence gate above. Main analysis requires mean Gaussian-corrupted probability and swap probability each at most half of clean probability. The strict subset requires swap probability at most one tenth of clean probability.

**Restoration.** Clean activations are restored at one token position across layers l−2 to l+2, clipped at boundaries: up to five layers, not an isolated layer. We trace residual input, MLP output and attention output. Normalised recovery is R = (p_restored − p_corrupted)/(p_clean − p_corrupted), using the relevant corruption baseline. Values may be negative or exceed one; they are not probabilities. Plot scales restricted to 0–1 can hide extremes.

**Statistics.** Core peaks use the last subject token for residual/MLP and the final token for attention. Gaussian grids are averaged over seeds. Paired peak layers are compared with Wilcoxon signed-rank tests; mean shifts have 5,000-resample prompt-bootstrap 95% intervals. The stored correction multiplies p-values by three within each model/subset. Intervals are unadjusted and estimate mean shift; Wilcoxon tests paired rank differences, so their decisions need not coincide. Jaccard overlap compares the five highest layers of aggregate curves, not per-prompt agreement.

**Reference check.** The saved Medium Hepatitis smoke test reports p_clean = 0.690842 and p_restore_all = 0.690842, with restoration fraction 1.0000. This supports the restore-all path but does not prove every individual patch, auxiliary diagnostic or interpretation is correct. The method follows the guide and ROME-style intervention design [1, 2].

![Seed-averaged Gaussian tracing for Hepatitis in GPT-2 Medium](gui_results/artifacts/gpt2-medium/heatmap_gauss_0_6a76d97b8b_seedmean.png)

*Figure 1. Medium single-prompt Gaussian heatmaps averaged over seeds. Components recover the answer at different positions and depths. This illustrates the intervention; population conclusions use the aggregates below.*

## 3. Core evidence and corruption sensitivity

Entries below are mean per-prompt peak layers, not actual fractional layer indices. Medium and Large use different retained sets, so this is not a paired model-size test [9].

| Model and component | Gaussian | Swap | Shift | 95% shift interval | Corrected p |
|---|---:|---:|---:|---|---:|
| Medium residual | 6.96 | 7.76 | +0.80 | [−1.24, +2.88] | 1.000 |
| Medium MLP | 4.72 | 3.40 | −1.32 | [−2.84, +0.36] | 0.153 |
| Medium attention | 16.96 | 17.28 | +0.32 | [−0.72, +1.28] | 1.000 |
| Large residual | 11.15 | 12.12 | +0.96 | [−1.69, +3.81] | 1.000 |
| Large MLP | 6.54 | 5.73 | −0.81 | [−2.96, +1.42] | 1.000 |
| Large attention | 24.27 | 26.62 | +2.35 | [+0.62, +4.50] | 0.072 |

Medium aggregate curve correlations are 0.970, 0.928 and 0.953 for residual, MLP and attention; Large correlations are 0.915, 0.734 and 0.989. Similar curves do not imply identical top layers: Large residual top-five Jaccard overlap is zero despite correlation 0.915.

**Strict-subset sensitivity matters.** Medium attention moves from 17.28 to 18.50 on 18 prompts: shift +1.22, interval [+0.61, +1.94], raw p = 0.0073 and corrected p = 0.0219. Large strict attention shifts +1.95 on 20 prompts, with corrected p = 0.0896. The Medium result crosses 0.05 under the saved three-component correction, which does not cover all models, subsets and exploratory analyses. It is sensitivity evidence, not a study-wide confirmatory discovery.

Nonsignificant main tests mean no detected peak shift under those tests. They do not prove equivalence and do not test whether restoration works. The strict result also makes “corruption never changes the location” unsupported.

![Role-aligned MLP recovery for Gaussian corruption and subject swap](gui_results/artifacts/gpt2-medium/role_aligned_hook_mlp_out_7ce5aadd26.png)

*Figure 2. Medium MLP recovery by token role, averaged over the 25 core prompts. Both conditions concentrate recovery near subject tokens, but magnitudes and layer profiles differ. Role sample counts vary with token lengths. This supports a broad spatial pattern rather than a unique storage point.*

The separate 22-prompt paired model comparison normalises depth by L−1 and corrects six component/method tests; none crosses 0.05. Its subject-site statistic maximises over subject tokens, unlike the last-subject core table. Absolute means should not be substituted between analyses [9].

## 4. Extended evidence and robustness

The extension retains 99 Medium prompts: 30 disease, 17 drug, 15 symptom, 20 organ and 17 relation. Large retains 119: 31, 31, 15, 26 and 16 respectively [9]. This broadens coverage but still conditions findings on competence and successful corruption.

**Selected versus random locations.** Locations are selected on Gaussian seeds 0–2 and evaluated on seeds 3–4. Residual/MLP selection searches subject positions; attention uses the final token. Random-layer recovery averages all layers at the selected position. “Held-out” therefore means noise seeds on the same prompts, not new facts. Inclusion gates still use the full seed set.

| Model and component | Held-out recovery and 95% CI | Random-layer recovery |
|---|---|---:|
| Medium residual | 0.673 [0.595, 0.752] | 0.414 |
| Medium MLP | 0.498 [0.423, 0.575] | 0.108 |
| Medium attention | 0.474 [0.407, 0.544] | 0.143 |
| Large residual | 0.840 [0.763, 0.916] | 0.420 |
| Large MLP | 0.495 [0.423, 0.569] | 0.103 |
| Large attention | 0.311 [0.265, 0.359] | 0.082 |

Selected locations have higher mean recovery than these controls. Stored tests against random layer, random position and random layer-position combinations use a nine-comparison correction within each model. This supports useful localisation under the intervention. Prompt-level inference may be optimistic when related templates or subjects are treated as independent.

![Extended Medium restoration against random controls](gui_results/artifacts/gpt2-medium/ext/baseline_random_layer_position.png)

*Figure 3. Extended Medium restoration controls with bootstrap intervals. Selected locations retain recovery on evaluation seeds; random locations recover less on average. The in-sample versus held-out difference illustrates selection optimism. This evidence concerns restoration utility, distinct from peak-shift tests.*

**Additional checks.** Each model has 13 complete retained paraphrase groups. Gaussian MLP within-fact peak standard deviation is 0.856 layers for Medium and 0.612 for Large, compared with shuffled baselines of 2.156 and 2.977. Wording sensitivity remains for other components and individual facts. CSV permutation p-values rounded to 0.000 do not mean literal zero probability. Noise sweeps use multipliers 1, 2, 3, 5 and 8, but populations change when too few prompts pass all levels; differences then mix noise and selection effects. Category p-values are exploratory, not the corrected core tests [9].

### Live five-fact diagnostic check

The GUI also runs a logit lens, paired ablation, attention knockout, a paraphrase test and attribution-patching head ranking. We traced five facts, chosen before the run, to check these diagnostics outside the saved study. This is a tool case study, not part of the five-seed analysis; it uses GPT-2 Medium, CPU, noise ×3, window radius 2, seed 0 and two template rewrites per fact, so it is descriptive only.

| Fact and target | Clean / corrupt p | Residual peak | MLP peak | Attention peak | Lens crossing | Knockout peak | Top head | Head effect |
|---|---:|---|---|---|---:|---|---|---:|
| Hepatitis → liver | 0.691 / 0.013 | L8·t2 | L5·t2 | L21·t9 | 16 | L20 (34%) | L20·H5 | 2.8% |
| Arthritis → joints | 0.849 / 0.007 | L21·t7 | L2·t2 | L17·t7 | 16 | L19 (6%) | L19·H15 | 1.1% |
| Aspirin → pain | 0.287 / 0.090 | L18·t8 | L5·t3 | L21·t8 | 10 | L16 (14%) | L0·H2 | 28.4%† |
| Malaria → mosquitoes | 0.398 / 0.011 | L2·t2 | L6·t2 | L19·t5 | 15 | L20 (13%) | L21·H12 | 3.5% |
| The heart → blood‡ | 0.326 / 0.000 | L19·t3 | L2·t2 | L5·t3 | 7 | L4 (99%) | L0·H11 | 0.1% |

*Peaks are grid maxima. Lens crossing is the first lens readout above the corrupted baseline (0 = embeddings); knockout is the layer whose blocked attention loses most of the clean-to-corrupt gap. † The summed head attribution for Aspirin was 3.7 times the observed gap, so its head effect is not interpretable. ‡ For The heart, corruption left p = 0.0002 and early attention knockout collapsed the model non-monotonically; its lens, attention, knockout and head entries are uninformative, not localisation evidence.*

| Component | Hepatitis | Arthritis | Aspirin | Malaria | The heart |
|---|---|---|---|---|---|
| Residual | 8/8/13 (0.18) | 21/4/7 (0.46) | 18/18/18 (0.55) | 2/2/2 (0.55) | 19/19/19 (1.00) |
| MLP | 5/5/5 (0.67) | 2/2/2 (1.00) | 5/5/5 (0.43) | 6/5/6 (0.55) | 2/2/1 (0.46) |
| Attention | 21/21/21 (1.00) | 17/17/21 (1.00) | 21/21/21 (0.55) | 19/14/13 (0.21) | 5/18/2 (0.12) |

*Peak layers for each rewrite; brackets give mean top-five-layer Jaccard against the original.*

MLP peaks stay at layers 2–6 and four attention peaks at 17–21 on the final token, while residual peaks scatter from 2 to 21. The early-MLP/late-attention pattern therefore reproduces without a shared layer. Knockout removes 6–34% of the gap at layers 16–20 on the four non-degenerate facts, so the late attention contribution is real but fact-dependent. Paraphrase stability is partial: mean Jaccard is 0.62 for MLP, 0.58 for attention and 0.55 for residual, only two facts keep attention overlap at 0.6 or above, and attention moves six layers on Malaria. Head effects are 1.1–3.5% on three facts, but the linear approximation over-attributes on Aspirin and under-attributes on The heart. Head rankings are therefore secondary, and each fact needs re-tracing before an edit [9].

![Live five-fact diagnostic overview](gui_results/live_diagnostics/five_fact_diagnostics.png)

*Figure 4. Live five-fact check in GPT-2 Medium (seed 0). Left: peak layers for residual, MLP, attention and attention knockout. Right: top-five-layer Jaccard overlap between each template rewrite and the original. The two flagged facts are discussed above.*

## 5. Editing, limitations and recommendation

### Exploratory editing

Project-scale ROME-style updates use a small prompt-derived key second moment with regularisation rather than the original large-corpus statistics [2]. The older multi-fact comparison has three facts per model and different sets: Medium uses arthritis, gastritis and glaucoma; Large uses arthritis, aspirin and gastritis. Its means cannot isolate a model-size effect. Medium held-out paraphrase gain averages 0.070 at traced layers versus 0.148 at random layers; Large averages 0.092 versus 0.074. These small, mixed outcomes do not establish a universal benefit from tracing-based edit selection [9].

The separate advanced archive contains five shared facts, one Gaussian seed (17), three sampled MLP layers per model, and 120 edit trials across rewrite, erase and amplify conditions, including attention edits. These are repeated conditions, not 120 independent facts. Its leave-one-fact-out prediction analysis holds out facts, but the small sample and sparse layer coverage limit generalisation. Both studies are exploratory and support testing edit outcomes directly [4, 10].

### Limits on interpretation

Restoration measures an intervention's effect on next-token probability. It does not prove exclusive parameter storage, medical truth or clinical reliability. Ablation and attention knockout test dependence under particular replacements or blocked paths; neither uniquely separates storage from transport. Five-layer windows limit precision. Tokenisation and matching exclude some facts. Probability-based competence is weaker than top-1 correctness. Prompt-bootstrap intervals do not account for every dependence among related subjects or templates. No global correction covers all main, strict, category, paraphrase and editing analyses.

### Reproducibility and evidence boundary

Saved core runs are Medium `7ce5aadd26` and Large `251cfae376`; the paired comparison uses a separate Large run `1f9d4633f1`. Saved outputs list TransformerLens 4.4.1, Transformers 5.20.2, PyTorch 2.11.0+cu130, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3 and Matplotlib 3.10.0. These describe the experiment environment, not the different backend requirements. The notebook installer remains unpinned; clean Colab execution must be checked before claiming exact reproducibility. CSVs, JSON summaries and figures are supplied, but raw per-seed NPZ grids are absent locally [9].

The live-app core now rejects multi-token targets and preserves downstream head-attribution gradients. Focused regression tests passed; saved notebook experiments were not rerun after those app changes. The GUI uses FastAPI, Next.js, React and Plotly, with a Streamlit fallback [8].

### Recommendation and conclusion

For Medium, investigate **MLP centre layers approximately 2–8 at subject positions**, with **attention around 16–20 at the final token** as a complementary dependency check. These are practical search ranges inferred from the distributions, not confidence intervals or guaranteed edit targets. Re-trace each proposed fact, compare alternative edit layers, and require transfer to unseen paraphrases plus low drift on unrelated controls. The evidence supports an early-MLP/later-attention pattern with uncertainty in exact peaks and sensitivity to corruption and filtering. A heatmap alone is insufficient grounds to deploy an edit.

## 6. References and evidence locations

[1] CAI4106. *Project P02 Student Guide: Where does GPT-2 store a medical fact?* Supplied course PDF, pp. 1–4 (method), 6–7 (deliverables and rubric).

[2] Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). *Locating and Editing Factual Associations in GPT.* NeurIPS. [Paper](https://arxiv.org/abs/2202.05262); [reference code](https://github.com/kmeng01/rome). Tracing and rank-one editing design.

[3] Zhang, F., and Nanda, N. (2024). *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* ICLR. [Paper](https://arxiv.org/abs/2309.16042). Corruption and metric sensitivity.

[4] Hase, P., Bansal, M., Kim, B., and Ghandeharioun, A. (2023). *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models.* NeurIPS. [Paper](https://arxiv.org/abs/2301.04213). Localisation versus editing.

[5] Radford, A., et al. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI. [GPT-2 repository](https://github.com/openai/gpt-2). Snapshots: [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium), [GPT-2 Large](https://huggingface.co/openai-community/gpt2-large).

[6] TransformerLens contributors. [TransformerLens repository](https://github.com/TransformerLensOrg/TransformerLens). Hook-based model inspection; saved core version 4.4.1.

[7] Local datasets: `dataset.json` (50 core records) and `bonusv2.json` (233 additional records, 25 paraphrase groups). Jack reports ChatGPT generation and team source review. The exact original review sources were not identified; `SOURCES.md` lists independent references for representative facts.

[8] Implementation libraries: [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [SciPy](https://github.com/scipy/scipy), [Matplotlib](https://github.com/matplotlib/matplotlib), [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [Pydantic](https://github.com/pydantic/pydantic), [Next.js](https://github.com/vercel/next.js), [React](https://github.com/facebook/react), [Plotly.js](https://github.com/plotly/plotly.js), [react-plotly.js](https://github.com/plotly/react-plotly.js), [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss), [Streamlit](https://github.com/streamlit/streamlit). Roles and document-generation dependencies: `SOURCES.md`.

[9] Evidence in `gui_results/artifacts/`: each model's `filter_log.json`, `run_config.json`, `summary_main.json`, `summary_strict_swap_0.1.json`, `peaks_per_prompt.csv`, and `ext/` tables. Figure 1: Medium `heatmap_gauss_0_6a76d97b8b_seedmean.png`; Figure 2: Medium `role_aligned_hook_mlp_out_7ce5aadd26.png`; Figure 3: Medium `ext/baseline_random_layer_position.png`. Paired comparison: `comparison/model_comparison/7ce5aadd26_vs_1f9d4633f1/`. Multi-fact edits: `outputs/rome_multifact_medium_vs_large.csv`. Live five-fact diagnostics: `gui_results/live_diagnostics/` (`summary.md`, `summary.csv`, `summary.json`, `five_fact_diagnostics.png`).

[10] Advanced study: `final.ipynb` advanced section and `web/frontend/public/advanced-research/`. Includes observations, coverage, effect intervals, shared-fact edits, correlations, held-out prediction and configurations. Separate from the five-seed core experiment.

The companion `SOURCES.md` maps sources to uses. `README.md` describes execution and artifacts. Jack reports team agreement on contributions and known AI use; dataset source details and any earlier AI history remain undocumented.
