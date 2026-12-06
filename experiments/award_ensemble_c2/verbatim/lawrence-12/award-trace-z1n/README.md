# award-trace-z1n (lawrence-12): strictly reference-free award candidate (+trace half2_perchar z1n)

**Question:** Does adding reasoning-trace `half2_perchar` cell evidence (`z1n`, strict cross-family null, student-own std) on top of `john-2/runs/award-entry-v2` (78.57 held-out, which only used answer `half2_perchar` `z1n`) improve held-out public score and secondary-teacher recall across all 43 students?

**Students:** all 43 (43/43 have trace scores from `john-2/runs/reason-all/scores` + `lawrence-2/runs/w70-score-reason/scores`; 9 public held out with `397bf0`/`5ea7dc` excluded together; 34 private including all 5 Apertus and 2 private 70B). **Teachers:** all 8 active (`llama405 = 0`; trace scores cover the 6 trace teachers `large`, `beam`, `inkling`, `muse`, `ergo`, `nemotron`). **Capabilities:** all 4.

**Method:** Strictly reference-free (no base model, no same-architecture peers, no weight groups, no twins). On top of `~/agents/john-2/runs/award-entry-v2/{heldout_43,predictions}.json`, apply `P_new = clip(sigmoid(logit(P) + b * z1n_trace[T, c]), 0, 0.99)` where `z1n_trace` is the `half2_perchar` within-prompt centered trace score minus the cross-family negative null, divided by the student own std across valid trace cells, clipped to `[-3, 3]`.

**Command:** `~/agents/reid-1/repo/.venv/bin/python ~/agents/lawrence-12/runs/award-trace-z1n/build.py` (CPU only, dry runs only; NOT submitted).

**Results:** See `log.txt`.
- `b=0.40`: `heldout_43_b0.40.json` / `predictions_b0.40.json` (43 students, full dry run 100.0).
- `b=0.50`: `heldout_43_b0.50.json` / `predictions_b0.50.json` (43 students, full dry run 100.0).
