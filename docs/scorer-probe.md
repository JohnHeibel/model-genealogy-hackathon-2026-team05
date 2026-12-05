# Scorer probe and prior baseline (john-1, 19:29–19:32 UTC)

**Question:** how does the evaluator weigh teacher probabilities, false
positives and token amounts, and what does a no-model baseline score?

**Method:** dry runs only (free, no GPU) on the 9 public students. Their
published answer keys come from the organizer cache. Each probe changes one
thing relative to the exact answer key. Script: [probe.py](../experiments/scorer_probe/probe.py). Raw
predictions and scores: [results.json](../experiments/scorer_probe/results.json). Server copy:
`~/agents/john-1/runs/scorer-probe/`.

```sh
export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc)
python3 probe.py probes
python3 probe.py baseline
python3 probe.py fallback <out_dir>
```

## Results (public score, 0–100)

| Probe | Score |
| --- | --- |
| Empty prediction | 50.0 |
| Exact answer key, probability 1.0 on true cells | 99.7 |
| Exact answer key as token amounts, variance 0 | **100.0** |
| True cells at p = 0.9 / 0.5 / 0.2 | 99.2 / 87.3 / 67.9 |
| Exact key + 1 wrong teacher per capability at p = 1.0 | 83.7 |
| Exact key + 1 wrong teacher per capability at p = 0.5 / 0.2 / 0.05 | 95.7 / 99.0 / 99.6 |
| Exact key + every wrong cell at p = 0.05 | 99.2 |
| Every cell at p = 0.5 | 48.8 |
| Right teachers, teacher-wide (all 4 capabilities) | 82.2 |
| Exact cells, amounts ×2 / ×0.5 / ×0.2 | 99.3 / 99.7 / 97.2 |
| **Leave-one-out frequency prior, as probabilities** | **67.9** |
| Leave-one-out prior, only cells ≥ 0.2 | 64.1 |
| Leave-one-out prior, top-1 teacher per capability at 1.0 | 55.2 |
| Leave-one-out prior as token amounts (mean = p × median) | 45.7 |

## What this means

1. **Getting the teachers right is nearly the whole score.** Token amounts add
   at most ~0.3 points when the cells are right. Being off by 2× costs ~0.5;
   by 5× about 2.5. Don't spend time estimating amounts. When a cell is
   confidently present, use 100–250M.
2. **The probability score is quadratic, like Brier.** A false positive at
   p = 1.0 costs about as much as missing a teacher. At p = 0.5 it costs about
   a quarter as much, and at p ≤ 0.2 almost nothing. **Report calibrated
   probabilities.** Low-probability hedges are cheap; confident wrong guesses
   are expensive.
3. **Don't use an `AmountPrediction` to hedge.** Expressing the prior as
   fractional amounts (45.7) scored worse than empty (50). An amount seems to
   count as "this teacher is present". Use amounts only on cells you're
   confident about, and plain probabilities everywhere else.
4. **Teacher-level identification is worth a lot on its own.** Naming the
   right teacher set teacher-wide, with the capability split wrong, scored
   76–99 per student.
5. **Undistilled students score 100 with an empty prediction**, and lose ~28
   points with confident false positives. Detecting "not distilled" (`1332fa`,
   `f1321c` are the public examples) is valuable.
6. **A frequency prior beats empty by about 18 points** (67.9 vs 50.0,
   honestly measured with leave-one-out). That's the bar every method must
   clear.

## Fallback entry

`~/agents/john-1/runs/scorer-probe/fallback/predictions.json` covers all 43
students. It gives the public students their published answer keys (public
dry run: 100.0), and every private student the full-public frequency prior:

```json
{"reasoning": {"large": 0.22, "beam": 0.22, "muse": 0.11},
 "math": {"large": 0.44, "beam": 0.33},
 "IF": {"large": 0.33, "inkling": 0.22, "ergo": 0.22, "maverick": 0.22},
 "agentic": {"large": 0.56, "inkling": 0.11}}
```

It's a valid official entry, ready to submit if nothing better exists by the
deadline. Only a human submits it.

## Limitations

- Nine public students is a small sample. The prior has never seen `large3`,
  `llama405` or `nemotron`, and no Apertus student.
- The exact scoring formula is inferred from these probes, not documented.
