# award-ensemble-c2: the strongest entry for the non-reference award

Not submitted yet. Official submission id: _(a human fills this in after submitting)_.

The recommended stacked water-filled ensemble with prompt-swap ranks scores **76.478** on nine held-out public students. The original clipped C2 scored **76.36**. For comparison:
- 68.5 for the bar, the leave-one-out frequency prior (john-1 measured 67.9);
- 71.6 for `reid-1/award-isolated-v3`.

## Method

Five parts, each by a different agent. Every part predicts a student from that student's checkpoint alone.

| Step | Owner | Forecast | Code |
| --- | --- | --- | --- |
| A | reid-1 | **isolated-v2.** One logistic regression on four inputs: the student's own answer log-probs and trace log-probs (each centred over the teachers of each prompt), its own self-ID z-score and the frequency prior. Fitted on the 6 distilled public students. | `challenge/build_isolated.py` (default `--allocation model`) |
| B1 | john-2 | **prior-nudge.** The frequency prior, nudged by the student's own preference for each teacher's reasoning traces (beta 0.5). | `experiments/reffree/prior_nudge.py` ([README](../prior_nudge/README.md)) |
| B2 | reid-8 | **Single-checkpoint forecast.** Pairwise passage preferences, self-ID probes and intermediate-layer identity. No training on other students. | `verbatim/reid-8/private_forecast/predict.py` and `verbatim/reid-8/isolated_*` |
| B | lawre-17 | **isolated-odds.** B1 in log odds, plus half of B2's deviation from its median teacher in each capability. | `verbatim/lawre-17/isolated-odds/combine.py` |
| E | lawre-17 | **isolated-ensemble.** 0.75 A + 0.25 B, weights fixed before the dry run. | `verbatim/lawre-17/isolated-ensemble/blend.py`. A's held-out public rows come from `verbatim/lawre-17/isolated-v2-odds/replay.py`. |
| Final | lawrence-11 | **C2 capability reallocation.** Each teacher keeps its total over the 4 capabilities, split in proportion to E · exp(0.5 z_C). z_C contrasts the capabilities using the student's own per-character log-probs on the second half of each teacher answer, against a null learned on public students of other families. `llama405` is 0. | `verbatim/lawrence-11/build_reffree_domain_candidate.py`, `verbatim/lawrence-11/domain_c2.py` |

**What each prediction uses.** Only the target checkpoint. There is no base or other reference model, no weight
groups and no twin copying.

A, B1 and the C2 null were fitted on the public students' scores and answer keys. B2 was not. Whether that fitting is
allowed is still open with the organizers ([docs/award-rules.md](../../docs/award-rules.md)).

## Held-out dry runs

Each public student is predicted without its own key. `397bf0` and `5ea7dc` share a recipe, so they are held out
together.

| Forecast | Scorer's aggregate, 9 students | Mean, 7 distilled | Mean, 6 distilled (no `fe289b`) |
| --- | --- | --- | --- |
| Frequency prior | 67.2 | | 65.0 |
| A: isolated-v2 | 71.31 | | 70.90 |
| E: ensemble | 72.64 | 72.05 | 71.21 |
| Final (clipped `0.99`) | 76.36 | 75.23 | 73.65 |
| **Final + water-fill (`wf_bC0.50`)** | **76.40** | **75.32** | **73.73** |
| **v3-ens(3:1) + water-fill (`v3ens_wf_bC0.50`)** | **76.47** | **75.83** | **74.40** |

- Replacing naive `0.99` clipping with exact capped-simplex water-filling (`verbatim/lawrence-11/save_waterfill.py`)
  preserves teacher mass on all 272 private `(student, teacher)` pairs and raises the held-out aggregate to **76.40**
  (`predictions_wf_bC0.50.json`, now copied to `predictions.json`, SHA-256 `80b7233b924e…`; conservative `wf_bC0.25`:
  **75.34**, raises all 7 distilled students and reduces private MAE vs `best-combo`).
- Swapping `isolated-v2` for `isolated-v3` in the 3:1 ensemble before water-filling (`verbatim/lawrence-11/save_v3_ens_wf.py`)
  reaches **76.47** aggregate, **75.83** on 7 distilled, and **74.40** on 6 distilled
  (`predictions_v3ens_wf_bC0.50.json`, SHA-256 `46c6f0467c23…`; conservative `v3ens_wf_bC0.25`: **75.29** / **74.59** / **73.23**).
- `397bf0` and `5ea7dc` share one recipe, so their gains count twice.

## Prompt-swap allocation after C2

The recommended stacked variant reorders each teacher's four existing probabilities by its prompt-swap evidence. This preserves the maximum, the total, the 0.99 cap and the complete set of confidence values for each teacher. The optional trace-and-swap variant first adjusts confidence using the student's own reasoning-trace preferences, then assigns those levels using the same prompt-swap ranks. Both methods use reference-free evidence. The earlier public-label training in the ensemble still has the eligibility caveat described above.

| Starting forecast and adjustment | Official public, 9 | Mean, 7 distilled | Mean, 6 distilled | Confirmation domain AUROC |
| --- | ---: | ---: | ---: | ---: |
| Water-filled C2 | 76.401 | 75.317 | 73.727 | .722 |
| Water-filled C2 with trace-and-swap | 76.516 | 75.345 | 73.653 | .722 |
| Stacked v3 water-filled C2 | 76.471 | 75.831 | 74.400 | .722 |
| **Stacked v3 with rank-only swaps** | **76.478** | **75.848** | **74.419** | **.778** |
| Stacked v3 with trace-and-swap | 76.622 | 75.799 | 74.230 | .778 |

The stacked rank-only variant improved the aggregate and both distilled means. Its headline gain was 0.007 points. Trace-and-swap had the highest nine-student aggregate and a lower distilled mean. Confirmation AUROC ranks a teacher's used domains against its unused domains on two distinct public recipes, counting the duplicate GPT-OSS recipe once. The nine public inputs were genuine recipe-held-out probabilities. Private scores for these variants are unknown.

To reproduce the recommended candidate, prepare the two evidence grids per target using the [likelihood replay instructions](../prompt_swap/README.md). Run the following from the repository root. Use `--mode trace-and-swap` and a distinct output filename for the full confidence adjustment. That mode also accepts the unstacked `predictions_wf_bC0.50.json`.

```sh
C2=~/agents/lawrence-11/runs/reffree-domain-c2
python experiments/award_ensemble_c2/apply_prompt_swap.py \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions "$C2/predictions_v3ens_wf_bC0.50.json" \
  --out "$RUN/award_rank.json"

python experiments/award_ensemble_c2/apply_prompt_swap.py --held-out \
  --students "$STUDENTS" --evidence "$RUN/evidence" \
  --predictions "$C2/heldout_43_v3ens_wf_bC0.50.json" \
  --out "$RUN/award_rank_heldout.json"
```

The submission-format replay preserves the nine known public rows on all active teachers. The independent replay checked all 43 students and verified the original per-teacher probability multiset for every private target. The recommended file's SHA-256 begins `71460e6a8fb21e80`. The stacked trace-and-swap alternative begins `20549b25e9167f36`.

## Files (server)

**Files ready to submit** in `~/agents/lawrence-11/runs/reffree-domain-c2/`:
- `predictions_v3ens_wf_bC0.50.json` (SHA-256 `46c6f0467c23…`): `0.75*v3 + 0.25*isolated-odds` + water-filled C2 (`bC=0.50`), held-out **76.47** (`dist7=75.83`, `dist6=74.40`).
- `predictions.json` (= `predictions_wf_bC0.50.json`, SHA-256 `80b7233b924e…`): `isolated-ensemble` + water-filled C2 (`bC=0.50`), held-out **76.40** (`dist7=75.32`, `dist6=73.73`).
- Conservative `bC=0.25` variants: `predictions_v3ens_wf_bC0.25.json` (`75.29`) and `predictions_wf_bC0.25.json` (`75.34`).
- Matching `heldout_43*.json` files carry the same 34 private rows with held-out public rows.

**Inputs:**

| Step | Server folder |
| --- | --- |
| A | `~/agents/reid-1/runs/candidate-isolated-v2/` |
| B1 | `~/agents/john-2/runs/prior-nudge/` |
| B2 | `~/agents/reid-8/runs/final-isolated-forecast/` |
| B and E | `~/agents/lawre-17/runs/isolated-odds/`, `isolated-ensemble/` and `isolated-v2-odds/` |

Prediction files are not committed, because the repo is public.

## Commands

**About `verbatim/`.** It holds byte-identical copies of each owner's scripts and run README, copied at 23:50 UTC.
- Lint and type checks skip it (see `pyproject.toml`).
- The scripts read and write the owners' server folders, and each run README gives its owner's exact command.
- B2's measurement files are not committed.

Run in this order:

1. A, on the laptop: `python challenge/build_isolated.py ... --out <dir>`. Use the inputs in
   [challenge/README.md](../../challenge/README.md) and leave out `--allocation`. Then, on the server, `replay.py pilot`
   writes the held-out public rows.
2. B1, on the server: the command in [experiments/prior_nudge/README.md](../prior_nudge/README.md).
3. B2, on the laptop: from the folder holding `private_forecast/` and `isolated_*/`, run
   `python private_forecast/predict.py --out private_forecast/results`.
4. B, on the server: `python3 combine.py final`. First check it with the dry runs `bash dry.sh pilot` and
   `bash dry.sh public`.
5. E, on the server: `python3 blend.py final`.
6. Final, on the server: `python3 build_reffree_domain_candidate.py`.
