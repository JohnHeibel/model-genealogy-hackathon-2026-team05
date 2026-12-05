# Which reference-free comparisons detect distillation? (john-2, contrasts.py)

Signal: how likely the student finds each teacher's text (mean per-token log-prob), compared between teachers on the
same prompt (paired preference, C1). No base model anywhere.

| Comparison | Question it answers | Synthetic students (known teachers, held-out prompts) | Real public students, answers | Real public students, reasoning traces |
| --- | --- | --- | --- | --- |
| C1 raw paired preference (no null) | Is this teacher's text unusually easy for this student? | cell AUC 0.86 | 0.55 | **0.77** |
| C3 teacher presence, null from calibration students | Was teacher T used at all? | AUC 0.94, top 11/11 | 0.70, top 6/7 | **0.83**, top 6/7 |
| C2 capability contrast (no labels) | For which capability? | **AUC 1.00** (S5 mix localised exactly) | 0.51 (chance) | 0.42-0.49 (chance) |

Synthetic students: john-5's 11 LoRA students of the g12 base (9 single-teacher, a per-capability mix, large+large3),
trained on 50 prompts per capability, evaluated on the other 50. Real: the 7 distilled public students; the null for
teacher T is the mean over the other public students not trained on T (397bf0 and 5ea7dc held out together).

## What this says

1. **Distillation leaves a fingerprint that a single checkpoint reveals.** When the distillation is known and strong
   (synthetic), comparing teachers on the same prompts recovers the teacher and the capability almost perfectly, with
   no reference model and, for the capability, no labels at all.
2. **In the benchmark's real students the fingerprint is weaker and only teacher-wide.** Reasoning traces show
   which teachers were used (AUC 0.77 from the checkpoint alone, 0.83 calibrated). Final answers barely do. No
   comparison shows which capability a teacher was used for. The likely reason: the real students learned each
   teacher's reasoning style, and that style carries over across capabilities, unlike the synthetic students, which
   memorised a few hundred answers.
3. **So capability assignment in real students cannot come from the checkpoint's likelihoods.** It has to come from
   priors (which teacher tends to be used for which capability) or from other evidence. This is why every cell-level
   technique we tried looked weak and priors and twin copying dominated the score.
4. **Confounds that a single checkpoint cannot remove without calibration:** generic fine-tuning shifts (any
   fine-tune on these texts lifts ergo, beam and inkling; john-5) and kinship between the base and some teachers (all
   real g12 and w70 students prefer maverick/llama405 answers, whatever their teachers).

## The method that follows

Teacher presence from the checkpoint alone (traces, answers, self-ID), with a per-teacher null learned from labelled
public students; capability from the public (teacher, capability) frequency. That is the structure of
`reffree.py` (teacher one-hots = the null; prior = capability), used without twin transfer in
`predictions_notwins.json`.

Command (server): `uv run --locked python experiments/reffree/contrasts.py --texts texts_sys.jsonl --students
challenge/students.json --synth ~/agents/john-5/runs/synth-students --public-scores <reid-1 score-public>,<lawrence-2
w70 answers>`; traces: add `--no-synth --texts texts_reason.jsonl --public-scores <reason-all scores>,<lawrence-2 w70
reason>`. Outputs: `~/agents/john-2/runs/reffree/contrasts*.json`.
