# best-overall: official entry 2 (best-combo), private 82.73

The team's best private score. A human submitted it at 22:06 UTC: **private 82.727**, public 100, id
`0391b525-4bee-43c3-8dac-3084f360502d`.

It uses references that the non-reference award excludes: own-base features, weight groups and twin copying. So it
can't enter that award. The award entries are on branches `reid-1/award-ensemble-c2` and `reid-1/award-isolated-v3`.

## Method

| Step | Owner | What it does | Code |
| --- | --- | --- | --- |
| 1 | reid-1 | **candidate2-transfer.** One logistic regression on four inputs: john-4's clip/rank answer statistic (student minus base), john-2's reasoning-trace features, john-2's self-ID and the frequency prior. It is fitted on the 8 scored public students and softened (logit × 0.6). The 22 private students in john-3's weight groups are blended toward their group's public answer key: w = 0.75 for the 6 tight mates and 0.5 for the 16 block mates, halved for teachers the student's own self-ID doesn't confirm. The 5 Apertus students get reference-free features and the prior. | `challenge/build_candidate2.py` (groups hard-coded there), `challenge/transfer_blend.py`, `challenge/experiments2.py` |
| 2 | john-4 | **Sibling rules R1, R2.** Cap `llama405` at 0.05 unless it beats `maverick` by 0.15. Cap `large3` at 0.05 unless it beats `large`. | `verbatim/john-4/sibling_rules.py`, `verbatim/john-4/contrast_stats.py` |
| 3 | john-2 | **w70 twin blend.** The 2 private 70B students (`9a2b75`, `fb32c4`) are blended toward public `fe289b`'s key: w = 0.5 for `inkling`, 0.25 for the other teachers. | `experiments/best_combo/w70_blend.py` ([notes](../best_combo/README.md)). Reformatted for CI in `1cea7c0`; the logic is unchanged. |

`verbatim/john-4/` holds byte-identical copies of john-4's files from `john-4/lit-review`, the same files that ran on the
server. Lint and type checks skip `experiments/*/verbatim` (see `pyproject.toml`).

## Official entries

| Entry | Private | Difference from this entry |
| --- | --- | --- |
| 1 candidate-selfid-27 | 69.84 | Earlier model, no twins |
| **2 best-combo (this one)** | **82.73** | |
| 3 tier1-merge | 80.08 | Non-transfer models blended in, which diluted the twin transfers |
| 4 twin-ablation | 74.88 | The 24 twin blends removed (steps 1 and 3), nothing else changed |

Twin copying is worth 7.84 private points. The rest of the model is 5.04 points above entry 1.

## Before submitting it again

- `llama405` predates the organizers' removal of that teacher. Set it to 0 everywhere.
- Two files build on this one and have not been scored. Both set `llama405` to 0:
  - `~/agents/lawrence-5/runs/tier1-surgical/`
  - `~/agents/lawrence-5/runs/tier2-sharpen/`

## Prompt-swap candidate for the five untransferred g31 and GPT-OSS models

This follow-up starts from the exact entry 2 file. It uses the student's own reasoning traces to adjust each teacher's four confidence levels, and matched prompt swaps to rank its four domains. Each teacher keeps its total probability. The existing R2 rule takes precedence if a change to Large or Large3 would break a sibling cap. Eligibility comes from the original transfer groups and target families. Exactly five private student rows change. All active probabilities in the other 29 private rows and all nine public rows are preserved, including the 24 transfer rows and the five Apertus fallbacks. The exported file uses the current eight-teacher roster.

On the component model's nine recipe-held-out public rows after R2, the official dry-run score increased from **71.895 to 72.143**. The seven-distilled mean increased from **71.781 to 72.087**. Both distilled g31 students improved (+0.390 and +0.523), as did both GPT-OSS students (+0.562 and +0.665). The GPT-OSS pair shares a recipe. The undistilled g31 control fell 0.128 points. The confirmation within-teacher domain AUROC stayed at .722 while the probability error fell. The rank-only version using a different-architecture reference tied the public baseline, so this candidate uses the student alone for the added measurements. The original model and its transfer stages retain their existing reference dependencies.

These public results test the model component used on the eligible rows. Entry 2's original public file contains exact answer keys. The recorded 82.727 private score belongs to entry 2. The new candidate has no official private score.

Prepare the [reference-free evidence grids](../prompt_swap/README.md). Run from the repository root with the original best-combo input, whose SHA-256 begins `3bcdb20d9790a2bd`.

```sh
python experiments/best_overall/apply_prompt_swap.py \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions ~/agents/john-2/runs/best-combo/predictions.json \
  --out "$RUN/overall.json"

python experiments/best_overall/apply_prompt_swap.py --held-out \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions ~/agents/shamith-3/runs/identity-if/public/baseline.json \
  --out "$RUN/overall_heldout_proxy.json"
```

The held-out command applies the same R2 rule to the numeric public model forecast before the adjustment. The new submission-format candidate's SHA-256 begins `19ef0492db391f5c`. The original official submission can be reproduced with the original commands below.

## Files (server)

- `~/agents/john-2/runs/best-combo/`:
  - `predictions.json` (SHA-256 `3bcdb20d9790a2bd…`), the submitted file;
  - `step1_rules.json`;
  - `official_2.json`.
- `~/agents/reid-1/runs/candidate2-transfer/`: step 1 output.
- `~/agents/john-6/runs/twin-ablation/`: entry 4.

Prediction files are not committed, because the repo is public.

## Commands

Run in order. Step 1 ran on the laptop at commit `167226c`. `build_candidate2.py` and `transfer_blend.py` haven't
changed since then. `experiments2.py` has, so for an exact rebuild run `git checkout 167226c -- challenge/experiments2.py`.

```sh
python challenge/build_candidate2.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
  --scores <score-public + score-private scores> --trace-texts <john-2 reason-all code/texts_reason.jsonl> \
  --trace-scores <john-2 reason-all scores> --selfid <john-2 selfid-all> --john4 experiments/best_overall/verbatim/john-4 \
  --fallback <candidate-selfid-27 predictions.json> --out candidate2-transfer
python experiments/best_overall/verbatim/john-4/sibling_rules.py --students challenge/students.json \
  --predictions candidate2-transfer/predictions.json --out step1_rules.json --rules R1,R2
python experiments/best_combo/w70_blend.py step1_rules.json predictions.json challenge/students.json
```
