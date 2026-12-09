# CAI4106 P02 submission status

Updated 9 December 2026 against the supplied seven-page CAI guide and current saved artifacts. This replaces the obsolete November audit. Presentation work is outside this document update.

| Requirement | Current evidence and status |
|---|---|
| Clear question and stakeholder decision | Report and memo connect localisation and corruption sensitivity to controlled edit testing |
| GPT-2 Medium or Large with TransformerBridge | Both implemented in `final.ipynb`; saved results exist |
| Approximately 50 prompts with competence checks | 50 core candidates; 283 extended candidates including core; 99 Medium/119 Large extended prompts pass final gates. Competence is probability-based, not top-1 correctness |
| Gaussian and same-type swap experiment | Present with seeds 0–4, matching/filter logs and three-component results |
| Reference restoration check | Successful saved Medium smoke check; not blanket validation of all code |
| Required heatmaps and comparison figures | Saved for both models; selected figures embedded and explained in report |
| Variability and limitations | Bootstrap intervals, seed controls and explicit interpretation limits reported |
| Optional ROME-style editing | Saved results included as exploratory; older model comparison uses different facts; advanced study has five shared facts |
| Technical report, 4–6 pages | `REPORT.md` and six-page `REPORT.pdf`, including references |
| One-page stakeholder memo | `MEMO.md` and one-page `MEMO.pdf`, addressed to startup engineering lead |
| README and source citations | Updated entry point, paths, environment distinctions and source map |
| Contribution statement | Jack reports all five members confirmed the allocation, including his ROME editing; dataset sources and pitch approval remain undocumented |
| AI disclosure | Jack reports team confirmation of known ChatGPT, Codex and Claude Code use; dataset prompts, review process and earlier history remain unspecified |
| Pinned, end-to-end Colab execution | Still incomplete: notebook installer is unpinned, backend versions differ, and no new clean Colab execution was performed |
| All raw artifacts saved and accessible | CSV/JSON/figures present; raw per-seed NPZ caches must be recovered or regenerated |
| Dataset approval and provenance | Jack reports pitch approval, ChatGPT generation and source-based team review; exact review references and approval record not supplied |
| Model backup | Local Medium/Large snapshots present; course-required Drive backup not verified |
| Slides and presentation | Not created or modified in this task; remain a separate course requirement |

## Remaining actions

1. If available, attach the team's original medical source list, item-level review notes, ChatGPT generation prompts and pitch approval record; clarify any earlier AI use not captured in `AI_DISCLOSURE.md`.
2. Retrieve the raw tracing archive or regenerate it, and provide the actual access path in the README.
3. Pin a compatible research environment and validate a fresh Colab execution. Keep research and web-app environments clearly distinguished.
4. Confirm any additional instructor-specific formatting requirements. The report identifies all five members, their IDs, AAST University, Dr Wessam Askar and TA Ali Tarek.

The scientific wording now separates restoration utility, corruption-induced peak shifts and editing outcomes. It does not claim a unique storage location, statistical equivalence from nonsignificance, or a safe edit target from tracing alone.
