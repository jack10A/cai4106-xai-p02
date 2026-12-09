# P02 AI tool disclosure

**Status: Jack Ashraf reports that all five members confirmed the known AI assistance listed here on 9 December 2026.** He identified ChatGPT as the generator of both datasets. The extent of any earlier AI involvement beyond the uses documented here was not detailed.

## Observed assistance

OpenAI Codex was used on 4 December 2026 to review the project against the CAI4106 P02 guide; inspect source code, notebook outputs and saved artifacts; identify reporting and interpretation problems; and explain limitations of the evidence.

At the user's request, Codex changed the live tracing implementation to reject multi-token targets and preserve downstream gradient paths in head attribution. It added focused regression tests, updated related API/UI validation, and invalidated old browser trace records. The tests use a small synthetic attention model and mocked API validation; they do not constitute a full GPT-2 experimental rerun.

Codex also assisted with rewriting the technical report, stakeholder memo, README and submission checklist, preparing source and declaration documents, correcting overconfident GUI explanations, and formatting report/memo PDFs. It used local files and searched primary research sources to check references. Numerical results in these documents come from existing saved project artifacts, not newly generated full-model results.

On 9 December 2026, Codex added the team names and student IDs, AAST University course details, and Jack Ashraf's requested ROME attribution to the submission documents, then regenerated and checked the report and memo PDFs.

Jack reports that ChatGPT generated both `dataset.json` and `bonusv2.json`, and that the team reviewed their medical facts against sources. The generation prompts, exact sources and item-level review record were not supplied. The datasets are model-behaviour probes, not clinically validated reference data.

## Details not established by the supplied information

| Question | Team response |
|---|---|
| Which other AI tools, assistants or services were used? | Jack identified ChatGPT for dataset generation; he reported no further tools beyond ChatGPT, Codex and Claude Code. |
| Were datasets, fact wording or paraphrases AI-generated or edited? By which tool? | ChatGPT generated both datasets; Jack reports team source review. Generation prompts and exact review references were not supplied. |
| Was earlier notebook, GUI or editing code AI-generated or adapted? | The known Codex and Claude Code contributions are listed above and below; earlier history was not detailed. |
| Was AI used to draft earlier prose or interpret experimental results? | Known Codex documentation assistance is listed above; earlier history was not detailed. |
| Who reviewed generated code, sources, numbers and final claims? | Jack reports team confirmation of the disclosure, but individual review responsibilities were not specified. |
| Are additional dates, model names or interaction records required by the course? | No additional requirement was supplied. |

No claim is made here that all earlier work was human-authored or that every AI suggestion was independently verified by the team. Confirm the final text alongside `CONTRIBUTIONS.md`. AI assistance does not replace the team's responsibility for understanding and defending the submitted methods and conclusions.

## Additional assistance: Claude Code, 4-5 December 2026

Claude Code (Anthropic) was used in the project folder to: review the code, GUI and notebook outputs (read-only); add a logit-difference metric, foil token and top-1 check to `p02_tracing_core.py` and the API; add the Metric check panel and the Extra statistics tab to the dashboard; align the live edit's optimiser settings with the notebook's; write `scripts/extra_stats.py`; and add regression tests. `final.ipynb` was not edited or rerun. The new statistics are computed from saved CSVs, and the script verifies it reproduces the notebook's mean shifts before computing anything new. Changes were checked by running the unit tests, a real GPT-2 Medium trace and edit through the API, and rendering the dashboard with real data. Jack reports that the team confirmed this entry on 9 December 2026.
