# Intermediate identity contrast

Across nine public targets and 324 capability–teacher cells, the frozen intermediate-layer correction lowered the primary forecast's Brier score by 0.000138. It made a measurable correction for eight students, with a lower Brier score on each. The public weights-only student had no eligible paired depth measurement.

| Forecast | Brier ↓ | Pooled cell AUC ↑ | Within-student teacher AUC ↑ |
|---|---:|---:|---:|
| Uniform | 0.077160 | 0.5000 | 0.5000 |
| Intermediate layers alone | 0.077036 | 0.6664 | 0.6329 |
| Primary | 0.073760 | 0.6982 | 0.7063 |
| Primary with intermediate layers | 0.073622 | 0.7090 | 0.7063 |

The last column gives equal weight to each of the seven students with both present and absent teachers. Each teacher's score is the mean of its four capability probabilities. Two students have no positive teacher and contribute only to the first two metrics.

Three 60-layer students account for 97.7% of the total Brier improvement. For each, self prompts gave the shared Llama group less intermediate-layer support than neutral prompts. The correction reduced the odds assigned to Maverick and Llama 405B by about 7–8%. The combined forecast preserved the primary's within-student teacher AUC for every student. This public result supports a small correction for generic brand mentions. Its private transfer and its ability to identify individual teachers remain unverified.

For one configured target, run `python challenge/isolated_depth/depth.py --target 1332faaf`. For a weights-only target, pass `--weights-only`. To apply the output to an existing single-target probability grid, use `depth.apply(grid, evidence)`. The extractor has no roster, labels, teacher-generated responses or scoring API dependency. The frozen protocol specifies the prompt and layer pooling. Running `python challenge/isolated_depth/evaluate.py` checks the four frozen file hashes and reproduces `public.json` from the cached public primary grids and the public answer keys.
