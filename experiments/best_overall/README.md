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
