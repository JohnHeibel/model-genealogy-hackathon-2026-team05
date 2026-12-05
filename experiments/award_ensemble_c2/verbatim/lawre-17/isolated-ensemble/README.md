# No-twins ensemble

The fixed blend gave 75% weight to reid-1's isolated-v2 logistic forecast and 25% to lawre-17's trace-prior forecast adjusted by reid-8's within-target teacher evidence. All three inputs score each target independently at inference. Two inputs use labeled public training data. There is no sibling selection, shared-recipe inference, weight comparison, or transfer of another checkpoint's answer key. Public rows are held-out probabilities. The GPT-OSS pair was excluded together during validation.

| Public dry run | Isolated-v2 | Ensemble |
| --- | ---: | ---: |
| Two-student pilot aggregate, d3b383 and 397bf0 | 73.1800 | 74.5688 |
| Nine-student official aggregate | 71.3071 | 72.6419 |
| Unweighted mean of six distilled Gemma/GPT-OSS student scores from the nine-student call | 70.8959 | 71.2115 |

Both gates were set before the nine-student dry run. Four student scores improved and five declined. The identical-recipe GPT-OSS pair gained 3.25 points apiece, fe289b gained 1.81, and 378bfb lost 3.48. The two GPT-OSS results provide one recipe's evidence. The earlier 75.6 figure for isolated-v2 is the unweighted nine-student mean. Use the official aggregate for comparisons with this table. With only nine public students, the private score is uncertain. The full-file dry run reproduced 72.64193365193285. Official submission is for a human. The organizers' treatment of training on public keys for the isolation award was unresolved in the source run.

The final file contains all 34 private students plus public 378bfb, d0f25b, 1332fa, d3b383, fc7a68, f1321c, 397bf0, 5ea7dc, fe289b. Every student has four capabilities (reasoning, math, IF and agentic) and eight active teachers (large, beam, inkling, muse, ergo, maverick, large3 and nemotron). SHA-256 is `c23226a7d8b28903164b45be2745176a8cfe448453bd3726ff44d35b037ef4e9`.

Reproduce on the team server in `~/agents/lawre-17/runs/isolated-ensemble` with `python3 blend.py pilot`, `python3 blend.py public`, and `python3 blend.py final`. The first two commands require the team dry-run environment. Source commit `65c02405d2ade0106a9e77f73047fbc6310abfd6` in `~/agents/lawre-17`. Public inputs and per-student scores are archived alongside the script. The sibling folders isolated-v2-odds and isolated-odds contain baseline regeneration code and inputs.
