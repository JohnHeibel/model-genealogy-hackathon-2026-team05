# submit-reason-g12 (john-2): candidate files with reasoning-trace floors, for a HUMAN to submit

**Base:** reid-1 ~/agents/reid-1/runs/candidate-selfid-27/predictions.json (unchanged except below). **Students changed:** private g12 only. **Teachers:** the 6 with reasoning traces. **Capabilities:** all 4.

**Rule:** per student and capability, from ~/agents/john-2/runs/reason-all/features.json (family-centred reasoning-trace scores; g12 public cell AUC 0.88, top-1 right 6/8): top teacher p = max(p, 0.65), runner-up p = max(p, 0.30). Code: ~/agents/john-2/runs/reason-all/code/build_reason_submission.py. Both files: all 43 students, ids match STUDENT_MODELS, load in DistillationPrediction, values in [0,1]. Not dry-run by john-2 (permission system blocked using the team key).

| File | Students changed | Cells |
| --- | --- | --- |
| predictions_safe.json | 9 (038c3e 3ebcc2 5ca812 9870ba a39835 b38a45 c65c6a c6777c fa705e) | 58 |
| predictions_all19.json | all 19 private g12 | 119 |

The 10 left out of the safe file have the same top teacher in every capability: ergo for 536a63 5ba3ff 7d6c36 81ae97 9c7723 c7d392 db5bb7 e1242b fcc75b, large for 7bb2db. Ergo detection was never validated on a public g12 student and failed on oss; self-ID supports ergo only for db5bb7/e1242b/fcc75b, and says Inkling (+18..21) for the 6 in the 378bfb block.

**Sanity check** (reid-1 held-out predictions for the public g12 students, cell MSE before -> after): 378bfb 0.104 -> 0.054, d0f25b 0.072 -> 0.075. The floors were picked after seeing these same 2 students.

**Suggested slots:** (1) candidate-selfid-27 as is, (2) predictions_safe.json: the private-score difference measures the reasoning traces, (3) predictions_all19.json only if (2) helped: tests the ergo pattern.
