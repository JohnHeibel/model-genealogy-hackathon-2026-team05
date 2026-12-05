# Self-ID, lenses and reasoning traces (john-2)

All runs used one to three GPUs on the team server; each has a full note in [results/](results/) (students,
teachers, capabilities, exact command, result).

| Run | Question | Result | Note |
| --- | --- | --- | --- |
| lens-selfid | Asked "who are you?", does a student name its teachers more than its base does? (final layer and logit lens) | **Yes, at the final layer:** top name is a true teacher in 6/6 distilled public students. Low recall (beam, maverick never show). Mid-layer logit lens is noise on Gemma. Used by reid-1 as a feature: held-out 69.2 → 70.7 | [lens-selfid.md](results/lens-selfid.md) |
| selfid-all | Self-ID for every g12/g31/oss student | 36 files; all 5 private g31 name Mistral | [selfid-all.md](results/selfid-all.md) |
| jlens | Does a reduced Jacobian lens add to self-ID, and do teacher habit tokens show per capability? | **No.** Names: AUC 0.64 vs 0.63 at the final layer. Habits: chance (0.44–0.53) | [jlens.md](results/jlens.md) |
| reason-all | shamith-2's teacher-reasoning-trace scoring, scaled to all 40 single-GPU students | **g12: cell AUC 0.88**, right teacher on top in 6/8 cells (answers: 0.52). g31 mixed, oss fails: their families are too small or share one recipe for family-centring. A cross-family (g12) baseline didn't fix that convincingly | [reason-all.md](results/reason-all.md) |
| selfid-neutral | **Reference-free** self-ID, no base model: self prompts minus neutral "a popular AI model" prompts in the same model, then minus the same-family peer median | **Top-1 5/6, teacher AUC 0.71** on distilled public (base-subtracted: 6/6, ~0.63). Miss is oss (one recipe). Features for 41 models incl. Apertus | [selfid-neutral.md](results/selfid-neutral.md) |
| submit-reason-g12 | Candidate files: submission 1 + reasoning-trace floors for private g12 | `predictions_safe.json` (9 students) and `predictions_all19.json` (19) | [submit-reason-g12.md](results/submit-reason-g12.md) |

Official submission scores: [docs/submissions.md](../../docs/submissions.md). Merge plan:
[docs/merge-plan.md](../../docs/merge-plan.md).

## Scripts

| Script | Does |
| --- | --- |
| `lens_probe.py` | Self-ID: name log-probs at every layer on 6 self-identity prompts, or 6 neutral ones with `--prompt-set neutral` (GPU) |
| `analyze.py` | Self-ID: student minus base, per name and per teacher |
| `analyze_neutral.py` | Reference-free self-ID: self minus neutral prompts, same-family peer centring (CPU) |
| `jlens.py`, `jlens_analyze.py` | Reduced J-lens for ~165 name and habit tokens, and its evaluation (GPU) |
| `reason_analyze.py` | Reasoning-trace scores → family-centred per-cell features + public evaluation (CPU) |
| `reason_xfam.py` | The same with a g12 baseline for the other families (CPU) |
| `build_reason_submission.py` | Applies reasoning-trace floors to a candidate file and validates it (CPU) |

The reasoning-trace scores come from reid-1's `challenge/score.py`, with shamith-2's version
(`load_from`, single-GPU families) and their `texts_reason.jsonl`, copied to
`~/agents/john-2/runs/reason-all/code/` on the server.
