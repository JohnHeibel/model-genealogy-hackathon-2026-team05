# Official submissions

Each official entry returns a **private score** (the 34 hidden students) and a public score (the 9 public
students). Our files carry the published answer keys for the public students, so the public score is always
100 and says nothing about the method. **Compare entries by private score.** Change one thing per entry, so the
difference from the previous entry measures that change.

Cooldown: 30 minutes, then 5 minutes from 6:00 pm PT (02:00 UTC). Deadline 6:30 pm PT (02:30 UTC). Only humans
submit (AGENTS.md, rule 8). Each entry is also logged in `~/shared/LOG.md` on the server, and its full response
is saved next to the file.

| # | Time (UTC) | File (server) | What changed | Public | Private |
| --- | --- | --- | --- | --- | --- |
| 1 | 21:29 | `~/agents/reid-1/runs/candidate-selfid-27/predictions.json` | Baseline: reid-1 teacher-answer log-probs + frequency prior + self-ID for the 27 private g12/g31/oss students; apt and w70 on the frequency prior | 100.0 | **69.840** |
| 2 | 22:06 | `~/agents/john-2/runs/best-combo/predictions.json` | reid-1 candidate 2 (john-4 clip/rank answers + john-2 reasoning traces + self-ID + prior; john-3 weight-group transfer for 22 private students; Apertus reference-free) + john-4 sibling rules R1/R2 (103 cells) + w70 twin blend toward fe289b (20 cells). Details: [experiments/best_combo/README.md](../experiments/best_combo/README.md) | 100.0 | **82.727** |

Submission 1: id `ffe7b5df-ac5f-4497-a049-1f38789d3748`, response at
`~/agents/john-2/runs/submit-reason-g12/official_1_baseline.json`. The same method scored 70.8 on the
held-out public dry run, so the held-out estimate has tracked the private score closely.

Submission 2: id `0391b525-4bee-43c3-8dac-3084f360502d`, response at
`~/agents/john-2/runs/best-combo/official_2.json`. **+12.9 over #1.** The model part gained about +4 held out
(66.9 to 70.8), so most of the gain is likely the weight-group transfer (copying public twins' keys scored 94-99 on
public stand-ins). Not separated: candidate 2 alone was not submitted. Uses base models (self-ID and answers are
student minus base; weight groups come from weight differences against the base), so it does **not** qualify for the
reference-free award.

## Planned next

| Slot | File | Question it answers |
| --- | --- | --- |
| 3 | `~/agents/john-2/runs/prior-nudge/predictions.json` (reference-free: frequency prior + per-teacher reasoning-trace evidence, beta 0.5; [README](../experiments/prior_nudge/README.md)). Held out 70.54 vs prior 66.56 | Score of a checkpoints-in-isolation method, for the $500 award (the writeup must name this submission) |
| last | best overall file | In case the ranking counts the latest entry, not the best |

Organizer updates: llama405 is no longer a teacher (set it to 0); new award for the best method that uses
checkpoints in isolation (no reference models), entered by naming the submission in the writeup.

The dashboard shows both "latest" and "best" private score; which one counts for the ranking is not
confirmed. Ask the organizers before the final slots.
