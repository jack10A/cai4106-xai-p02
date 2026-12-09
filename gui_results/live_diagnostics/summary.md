# Five-fact live diagnostic validation

GPT-2 Medium on CPU; Gaussian noise ×3, window radius 2, seed 0; five facts across four dataset categories. Paraphrases are two hand-written template rewrites per fact (same seed and noise), intended to preserve the answer; they are not validated paraphrases.

## Localisation

| Fact | Category | p(clean) | resid peak | MLP peak | attn peak | lens crossing | knockout peak | knockout loss | top head | head effect |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Hepatitis → liver | dis_organ | 0.691 | L8 (t2) | L5 (t2) | L21 (t9) | 16 | L20 | 34.0% | L20·H5 | 2.8% |
| Arthritis → joints | dis_organ | 0.849 | L21 (t7) | L2 (t2) | L17 (t7) | 16 | L19 | 6.2% | L19·H15 | 1.1% |
| Aspirin → pain | drug | 0.287 | L18 (t8) | L5 (t3) | L21 (t8) | 10 | L16 | 13.7% | L0·H2 | 28.4% |
| Malaria → mosquitoes | dis_fact | 0.398 | L2 (t2) | L6 (t2) | L19 (t5) | 15 | L20 | 13.2% | L21·H12 | 3.5% |
| The heart → blood | organ | 0.326 | L19 (t3) | L2 (t2) | L5 (t3) | 7 | L4 | 99.2% | L0·H11 | 0.1% |

## Paraphrase robustness

| Fact | resid peaks | MLP peaks | attn peaks | Jaccard resid | Jaccard MLP | Jaccard attn |
|---|---|---|---|---:|---:|---:|
| Hepatitis | 8/8/13 | 5/5/5 | 21/21/21 | 0.18 | 0.67 | 1.00 |
| Arthritis | 21/4/7 | 2/2/2 | 17/17/21 | 0.46 | 1.00 | 1.00 |
| Aspirin | 18/18/18 | 5/5/5 | 21/21/21 | 0.55 | 0.43 | 0.55 |
| Malaria | 2/2/2 | 6/5/6 | 19/14/13 | 0.55 | 0.55 | 0.21 |
| The heart | 19/19/19 | 2/2/1 | 5/18/2 | 1.00 | 0.46 | 0.12 |

## Aggregates

- Mean Jaccard: resid 0.55, MLP 0.62, attn 0.58.
- Facts with mean Jaccard ≥ 0.6: resid 1/5, MLP 2/5, attn 2/5.
- Attention peak identical across all three variants on 2/5 facts.
- Original attention peaks: L21, L17, L21, L19, L5.
- Knockout peaks: L20 (34%), L19 (6%), L16 (14%), L20 (13%), L4 (99%).
- Top heads: L20·H5, L19·H15, L0·H2, L21·H12, L0·H11.

## Diagnostic flags

- Hepatitis: sum of head attributions = 0.19 x gap.
- Arthritis: sum of head attributions = 0.10 x gap.
- Aspirin: sum of head attributions = 3.72 x gap - attribution over-attributes (linear approximation unreliable).
- Malaria: sum of head attributions = 0.45 x gap.
- The heart: sum of head attributions = 0.01 x gap - attribution under-attributes (linear approximation unreliable).
- The heart: p_corrupt = 0.00022; attention knockout is non-monotonic (99% at L4, 0% at L5).

Caveats: one model, five facts, one noise seed; template rewrites are not validated paraphrases; head attribution is a linear estimate, not a per-head measurement.
