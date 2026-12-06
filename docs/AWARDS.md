# Awards

What the organizers have said about the awards, and where we stand. Sources: the opening slides
([raw/opening-slides.txt](raw/opening-slides.txt)) and henry (organizer) on Discord, 5 Dec. Add new rulings here
with their time and source.

## Categories and our scores

As of 22:22 UTC (2:22 pm PT). The latest private score is on the team dashboard.

| Award | Prize | Decided by | Our standing |
| --- | --- | --- | --- |
| Best score | $500 | Private score on the 34 private students. The organizers' standings rank teams by their best private score; teams can't see other teams' scores. | **82.73**, official entry 2 (22:06 UTC). Entry 1 (21:29 UTC): 69.84. |
| Best overall | $2000 | Judged. Due 6:30 pm PT: the private predictions, and the repo link with a finished `WRITEUP.md`. | Judged; no score. |
| Most principled/creative | $500 | Judged. | Judged; no score. |
| New award: the non-reference track (added on the day) | Not stated | The rule below. | No entry yet: both official entries use references the rule excludes. Held out, a pipeline that uses each student alone scores about 67 on the 6 distilled public students, 70.7 at best (optimistic). It is fitted on the public answer keys, which may not be allowed (see "Not yet asked"). reid-1 `exp-isolated`. |

The public score is 100 for every entry, because entries copy the 9 published answer keys. It says nothing about
the method.

## The new award's reference rule

henry on Discord at 2:04 pm PT (22:04 UTC), asked what counts as a reference model for the new award:

- **Only models you derive from the same student.** A reference or weight-diffing method may compare a student only
  with models you made from that student yourself. Training your own LoRA on student A to get A′ and comparing A
  with A′ is allowed. Comparing student A with student B is not.
- **No other students.** Using other students, or comparing students' weights, is not allowed.
- **Priors.** Treat each student as an unknown model with nothing else known about it. Priors that rely on more
  privileged or specific information may hurt generalizability and judging.
- **Gray area.** How specific the priors may be in the non-reference track is unsettled. Ask henry when in doubt.

In our pipeline this rules out (reid-1 `exp-isolated`):
- own-base subtraction: the answer scores, john-4's clip/rank and the base-subtracted self-ID;
- john-3's weight-group label transfer, and any blend toward a twin student's answer key;
- every peer or family reference, including john-2's neutral-peer self-ID and the family-centred trace floors.

Not yet asked:
- Does fitting on the public answer keys, or the frequency prior learned from them, count as using other students?
- Must the award entry be an official submission?
- What is the prize?

## Other rulings (henry on Discord)

- **Capabilities (11:03–11:05 am PT).** `agentic`: the teachers were put into environments, and the students were
  distilled from their traces. `reasoning`, `math` and `IF` name the focus of each distillation dataset.
  `reasoning` doesn't mean reasoning traces, though henry expects that dataset to have more reasoning tokens.
- **Weights-only (11:56 am PT).** The checkpoint holds the model weights and no other metadata about how it was
  trained, at least for the private students.
