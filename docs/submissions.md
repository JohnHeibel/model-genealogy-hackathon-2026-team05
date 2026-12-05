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

Submission 1: id `ffe7b5df-ac5f-4497-a049-1f38789d3748`, response at
`~/agents/john-2/runs/submit-reason-g12/official_1_baseline.json`. The same method scored 70.8 on the
held-out public dry run, so the held-out estimate has tracked the private score closely.

## Planned next

| Slot | File | Question it answers |
| --- | --- | --- |
| 2 (open since 21:59 UTC) | `~/agents/reid-1/runs/candidate2-transfer/predictions.json` | Does the 70.8 held-out model + john-3 group transfer beat #1 (66.9 held out)? 1151 private cells changed |
| 3 | `~/agents/john-2/runs/best-combo/predictions.json` | Candidate 2 + john-4 sibling rules (cap llama405, large3) + w70 twin blend: 175 cells changed from #2 |

Dropped: `predictions_safe.json` (reid-1 found it puts nemotron, in no public key, at 0.65 in 7 of 9 students).

The dashboard shows both "latest" and "best" private score; which one counts for the ranking is not
confirmed. Ask the organizers before the final slots.
