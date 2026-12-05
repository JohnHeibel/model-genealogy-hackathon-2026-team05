# reason-all (john-2): shamith-2 prefill-reason scaled to every single-GPU student

**Question:** does scoring teacher *reasoning traces* (not answers) under each student identify the teacher per capability once the family mean comes from all fine-tunes (incl. private), not 2 students?

**Students:** all 40 single-GPU students (g12 22 incl. base 1332fa, g31 8, oss 5, apt 5) + oss_base. Not w70. **Teachers:** the 6 with traces (beam, ergo, inkling, large, muse, nemotron); large3/llama405/maverick have none. **Capabilities:** all 4.

**Method:** shamith-2 code/texts copied to code/ (score.py with load_from + SINGLE_GPU_FAMILIES, texts_reason.jsonl = texts_sys rows with reasoning, resp := reasoning, 1024 chars). GPUs 1,4,5, 3 shards, 18 min. Analysis code/reason_analyze.py: per (teacher, capability) mean per-token log-prob, student minus base (apt: raw); minus the mean of the family's other fine-tunes (lso) or of fine-tunes outside the student's weight-diff group (lgo, pre-chosen main); centred over teachers per capability.

**Command:** for g in 1 4 5 (i=0..2): CUDA_VISIBLE_DEVICES=$g python code/score.py --texts code/texts_reason.jsonl --out scores --students-json code/students.json --select public,private,refs --shard $i/3 --log score.jsonl; then python code/reason_analyze.py --students code/students.json --texts code/texts_reason.jsonl --scores scores --answers <reid-1 score dirs> --out features.json

**Result (public distilled students, 6 trace teachers, cell AUC / right teacher top-1):**
| | reasoning traces | answers (reid-1 scores, same cells) |
| --- | --- | --- |
| all 3 families | 0.62 / 12 of 22 | 0.52 / 5 of 22 |
| **g12** (378bfb, d0f25b; 21-student family mean) | **0.88 / 6 of 8** (378bfb 4/4; d0f25b 2/4, truth in top 2 in all 4) | |
| g31 (d3b383 4/4 right; fc7a68 0/4, says ergo) | 0.45-0.50 | |
| oss (397bf0, 5ea7dc) | 0.40 (fails) | |
shamith-2's 0.97 with a 2-student mean shrinks to 0.88 with the real g12 family, which still holds up. Use it for **g12** (21 of 43 students, where answer log-probs are weakest); g31 only when strong; not oss. apt has no public check.

**Output:** features.json = {student key: {capability: {teacher: score}}}, lgo variant, 40 students incl. bases (ignore bases), higher = more likely. No dry run here (needs the team key; reid-1 runs those).

## reason-xfam (cross-family baseline, CPU, 21:19 UTC)

Generic shift G from the 21 g12 fine-tunes instead of the student's own family; variant A divides by scale, B regresses R on G (both fixed beforehand); code/reason_xfam.py, output features_xfam.json ({"A"|"B": {key: {cap: {teacher: score}}}}, g12/g31/oss/apt).
| | family-centred (lso) | xfam A | xfam B |
| --- | --- | --- | --- |
| g12 | 0.88, 6/8 | 0.65, 2/8 | 0.94, 5/8 |
| g31 | 0.45, 4/8 | 0.64, 3/8 | 0.63, 3/8 |
| oss | 0.40, 2/6 | 0.80, 4/6 | 0.80, 4/6 |
Caution: for oss the xfam top teachers (beam, beam, inkling, large) are identical to the raw vs-base pattern, which is the generic shape every family shows; the oss pair's real teachers happen to overlap it, as 378bfb's do. So the oss gain is likely coincidence, and the 2 oss public students are one recipe. g31: AUC up, top-1 down. Not trustworthy for g31/oss; let reid-1's held-out dry run decide, at low weight.
