# transfer-panel (john-2): the award method with nothing learned from the benchmark's labels

**Question.** Could we run our reference-free method on a brand-new checkpoint (say a new open release), where there
are no labelled sibling students? The award entry (submission 5, private 74.55) reads only the target checkpoint at
prediction time, but three of its parts were learned from the 9 labelled public students. This run replaces each one.

| Part of the award entry | Learned from | Replaced here by |
| --- | --- | --- |
| Null: how much an undistilled model prefers each teacher's text | public students not trained on that teacher | a panel of open models of other lineages |
| Strength: how evidence maps to a probability | regression and blend weights on public students | a 3-parameter logistic fit on synthetic students with known teachers |
| Frequency prior | public answer keys | nothing (dropped) |

**Students:** all 43. **Teachers:** the 8 active (`llama405` = 0). **Capabilities:** all 4. CPU only, existing
scores, dry runs only. No official submission.

## Method

- **Signal** (lawrence-11's): per-character log-prob of the second half of each teacher text under the model, centred
  over the teachers of each prompt, averaged per (teacher, capability).
- **Panel null.** The same signal from 4 open models: Gemma 12B (`1332fa`), Gemma 31B (`f1321c`), gpt-oss-20b
  (`oss_base`), Llama-3.1-70B (`w70_base`). A target never uses a panel model of its own lineage (`--panel strict`:
  both Gemma sizes count as one lineage, so Gemma students get 2 panel models, the others 3, Apertus 4).
  `z[T, c] = (target - panel mean) / pooled panel sd`.
- **Own-spread scaling** (`--selfnorm`): z is divided by the target's own robust spread over its cells, so a model with
  noisier scores is not over-read. Uses only the target.
- **Strength.** `P(T, c) = sigmoid(a + b1 z[T, c] + b2 zt[T])`, `zt` = mean of z over capabilities. Fitted on john-5's
  11 synthetic students (LoRAs of the Gemma 12B base on teacher text, held-out prompts), with the same panel null.
- **Traces.** The same z from reasoning traces is averaged into `zt`. The synthetic students have no trace scores, so
  the answer-fitted coefficients are reused (an assumption).
- The public answer keys are read only to print AUCs and to fill the public rows of the full file.

## Results (9 public students; no label is used, so no hold-out is needed)

| Variant (fitted strength) | Teacher AUC | Cell AUC | Dry run | 7 distilled |
| --- | --- | --- | --- | --- |
| Empty file | | | 50.0 | |
| strict panel, answers | 0.706 | 0.701 | 58.52 | |
| strict panel, answers + traces | 0.793 | 0.786 | 61.36 | |
| loose panel, answers / answers + traces | 0.721 / 0.810 | 0.693 / 0.771 | 63.30 / 61.81 | |
| strict + own-spread scaling, answers | 0.748 | 0.721 | 65.38 | |
| **strict + own-spread scaling, answers + traces** | **0.836** | **0.778** | **66.50** | **65.6** |
| loose + own-spread scaling, answers + traces | 0.821 | 0.773 | 63.39 | |
| Frequency prior (uses the public keys) | | | 68.5 | 66.2 |
| Award entry, submission 5 (trained on the public keys) | 0.87 (traces) | | 76.47 held out | 75.7 |

- **Ranking transfers.** With no labels, the panel null finds the teachers with AUC 0.84, against 0.87 for the null
  learned from labelled students.
- **Calibration is where the labels paid.** The label-free file scores 66.5: 16.5 above an empty file, 2 below the
  frequency prior and 10 below the award entry.
- **Own-spread scaling fixes the false alarms on undistilled models.** Without it the Gemma 31B base scores 51 to 56
  (teachers flagged on a model that has none); with it, 89 to 94.
- **The strength fitted on synthetic students is about right.** Halving or doubling it lowers the score in the best
  variant (56.7 and 62.3).
- **Weak spots:** `d0f25b` 50 and `378bfb` 56 (secondary teachers and a main teacher without `large`), `fe289b` 59.

## Caveats

- The panel is 2 to 4 models. A real panel would be 10 to 20.
- Two panel members (`1332fa`, `f1321c`) are the benchmark's own base checkpoints. We know they are undistilled from
  their empty answer keys; for a real case the panel would be public releases.
- The synthetic students are all Gemma 12B LoRAs and mostly one teacher across all capabilities. lawrence-14 is
  training ones with secondary teachers (`synth-cal`); refit with `--synth` when they have scores.
- The best variant was picked among 8 by looking at the public dry runs.
- All of this is still within one benchmark: the same 8 teachers, small open models fine-tuned on teacher text.

## Files and commands

Server folder `~/agents/john-2/runs/transfer-panel/`: `log.txt`, `log_selfnorm.txt`, `pred_*.json` (all 43 predicted),
`full_*.json` (public rows are the answer keys), `predictions.json` = `full_strict_selfnorm_ans+trace_x1.json`.

```sh
cd ~/agents/john-2/repo && export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc)
uv run --locked python ~/agents/john-2/runs/transfer-panel/panel.py --out ~/agents/john-2/runs/transfer-panel \
    --panel strict --selfnorm --dry
```
