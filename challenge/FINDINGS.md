# Findings: methods tested on 5 Dec 2026 (team05)

Every method the team tried today and what it showed, as of 20:50 UTC. Scores are dry runs on the 9 public
students (100 is perfect, 50 an empty entry) unless noted. "Held out" means each public student is predicted
by a model fitted without it. Run folders are on the server under `~/agents/<agent>/runs/`, and each result
has a line in `~/shared/LOG.md`. Teammates' results are as they logged them; reid-1 did not rerun them.

## Bottom line

- **Best held-out predictor:** reid-1's teacher-answer log-probs + frequency prior + john-2's self-ID score,
  softened. It scores **70.8** over the 9 public students and **69.8** over the 6 distilled ones, against 68.5
  and 66.2 for the frequency prior alone. The candidate file for all 43 students is
  `~/agents/reid-1/runs/candidate-selfid-27/predictions.json`. It is not submitted.
- **Strongest single signals:** self-ID, whose top teacher is a true teacher for 6 of 6 distilled public
  students. Also teacher reasoning traces scored under the students (cell AUC 0.97 on g12, shamith-2), which no
  predictor uses yet.
- **Weights show which students were trained alike, not by which teachers.** That supports copying a public
  answer key to near-identical private students. Copying pays only if they share teachers, which on public
  pairs breaks even at about 40%.
- **No-go:** token-embedding fingerprints, the style of generated text, J-lens and habit tokens, shared rare
  answers, activation shifts, and subtracting the shift a family's fine-tunes share.

## How the scorer works (dry-run probes)

reid-1 `challenge/probe_scoring.py` and `challenge/probe_partial.py` (results in `challenge/probes.jsonl`);
john-1 `scorer-probe`.

| Submitted | Score |
| --- | --- |
| Empty entry (all 0) | 50.0 |
| Answer key at p = 1 | 99.7 (99.9 with exact token amounts) |
| Answer key at p = 0.9 | 99.2 |
| Answer key, plus 0.1 on every other cell | 98.0 |
| 0.12 (the base rate) everywhere | 58.8 |
| 0.5 everywhere | 48.8 |
| 1 everywhere | 23.2 |

One manipulation per public student (`partial_A`, `partial_B`):

| Manipulation | Score |
| --- | --- |
| Base model: 0.05 everywhere / 0.12 everywhere | 99.5 / 96.8 |
| Base model: one false cell at 1 / a false teacher in all 4 capabilities | 80.3 / 72.5 |
| Answer key + one false cell (a teacher it doesn't have) | 79.5 |
| Answer key + a false teacher in all 4 capabilities | 71.8 |
| Answer key minus the only cell of one true teacher | 80.0 |
| True teachers, each in a wrong capability | 84.3 |
| The one true teacher, in 1 of its 4 capabilities only | 91.6 |
| True teachers at 1 in all 4 capabilities (capabilities over-predicted) | 81.2 |
| True teachers at 0.5 in all 4 capabilities | 78.6 |
| True cells at 0.75 / 0.5 / 0.25, rest 0 | 96.1 / 85.0 / 66.5 |
| Answer key + 0.1 on the other capabilities of true teachers | 99.5 |

What this means:
- **Teacher presence dominates.** A false or missed teacher costs about 20–28 points. Putting true teachers
  in the wrong capabilities costs much less: all three misplaced cost 16 in total.
- **Small probabilities are nearly free:** 0.05 on every cell of a base model costs 0.5 points.
- **Token amounts are worth under a point.** john-1's leave-one-out frequency prior scores 67.9.

## Teacher-answer log-probabilities (reid-1)

The 9 teachers answered 400 probe prompts through OpenRouter: 100 per capability, from public benchmarks, giving
3,573 answers (`challenge/texts_sys.jsonl`). Each student and its base model scored every answer under its own
chat template: 8 public students, the gpt-oss base and 32 private students, on GPUs 2–3, in 1–4 minutes
per model, with no errors.

The features are built in four steps:
1. Take the per-character log-prob of the first L characters.
2. Subtract the base model's.
3. Centre across teachers within each prompt.
4. Summarise as a z-score per capability and teacher.

A logistic regression then predicts each public student held out in turn. Runs: `score-public`,
`score-private`, `predict-public9`, `predict-public9-selfid`, `candidate-g12-selfid`, `candidate-selfid-27`.

Held-out results on the 8 scored public students. fe289b, the 70B model, is unscored and gets the prior in
every row.

| Variant | 9 public: raw / softened | 6 distilled: raw / softened | Cell AUC | Brier |
| --- | --- | --- | --- | --- |
| Frequency prior alone | 68.5 / – | 66.2 / – | 0.83 | 0.070 |
| Log-prob features + prior | 69.2 / 69.2 | 64.7 / 65.6 | 0.78 | 0.071 |
| + family adjustment (32 private peers) | 67.4 / 67.8 | 62.5 / 63.9 | 0.72 | 0.075 |
| Self-ID + prior, no log-prob features | 67.6 / 68.7 | 67.3 / 68.5 | 0.86 | 0.049 |
| **Log-prob + prior + self-ID (top teacher above 2.5): the candidate** | **70.7 / 70.8** | **69.3 / 69.8** | **0.88** | **0.048** |
| Same, self-ID as a raw score clipped to [−5, 10] | 69.7 / 70.7 | 66.1 / 68.4 | 0.89 | 0.055 |
| Family adjustment + self-ID | 69.5 / 69.6 | 68.3 / 68.7 | 0.86 | 0.053 |

The columns:
- **Raw** means no mapping; **softened** means logit × 0.6.
- **AUC and Brier** are on the unmapped probabilities over 288 cells, 24 of them true. Predicting 0
  everywhere gives Brier 0.083.
- **The family adjustment** subtracts the mean shift of the family's other fine-tunes. With only 16 private
  peers it was worse still: 65.3, AUC 0.63.

An earlier sweep scored only 7 public students; fc7a68 was still on the prior. It used the same protocol.

| Setting | Dry run | Cell AUC |
| --- | --- | --- |
| L = 256, z, no prior | 60.1 | 0.55 |
| L = 256, z, + prior | 69.5 | 0.77 |
| L = 256, z, + prior, C = 0.1 | 69.2 | 0.75 |
| L = 1024, z, + prior | 69.8 | 0.78 |
| L = 1024, z, + prior, C = 0.1 | 69.5 | 0.74 |
| L = 1024, raw shifts instead of z, + prior | 66.7 | 0.78 |

Mappings, tested on L = 256 + prior:

| Mapping | Score |
| --- | --- |
| Identity | 69.5 |
| Soften (logit × 0.6) | 69.4 |
| Raise every cell to at least 0.3 / 0.6 × its teacher's highest probability | 69.4 / 68.7 |
| Sharpen (logit × 1.5 / 2.5) | 67.9 / 66.2 |
| Threshold at 0.5 | 63.6 |

Findings:
- **The log-prob features alone lose to the prior on distilled students** (64.7 vs 66.2), and they lower the
  cell AUC (0.78 vs 0.83). Their small overall gain comes from the two base models, which get zero features by
  construction. Combined with self-ID they add 1–2 points.
- **The fine-tunes of one base share a large common shift.** The g12 public students 378bfb and d0f25b have
  different teachers, yet their shift profiles correlate 1.00, and still 0.95 after removing the family mean.
  Removing that shared shift lowered every dry run.
- **The profiles track the training recipe, not the teachers.** d3b383 and fc7a68 share their teacher but
  correlate −0.63 after removing the family mean.
- **Apertus has no usable base.** The official base is gated, and de732c has the base's file layout but isn't
  closest to the other four. 627607 and f4d6b9 are near-identical, which shamith-1's weights confirm. The
  Apertus students stay on the prior.
- **The 70B students weren't scored** (fe289b, 9a2b75, fb32c4). Each needs 2 GPUs, and they're worth about
  0.1 points, so they stay on the prior.

## Self-identification (john-2, john-3)

Each student is asked who it is: 6 prompts, each with an assistant prefill. Each teacher's score is how much
more likely its name is than under the base model. Runs: john-2 `lens-selfid`, `selfid-private`, `selfid-all`;
john-3 `selfid-g12-private`.

- **Public students:** the top name is a true teacher for 6 of 6 distilled students: inkling for 378bfb; ergo
  for 397bf0 and 5ea7dc; large for d0f25b, d3b383 and fc7a68. Recall is low: beam and maverick never showed for
  them. large and large3 share the name "Mistral", so they can't be told apart.
- **Private students:**
  - 378bfb's block of 11 g12 students names Inkling (+18 to +21), and d0f25b's block of 10 names Mistral (+4
    to +9).
  - All 5 g31 students name Mistral (+6.7 to +10.3).
  - 466465 names Ergo and d13727 names Reflection/Beam (+2.4); 9e85d3 names nothing.
  - The Apertus and 70B students aren't covered.
- **Reading middle layers (J-lens) adds nothing** over the final layer: teacher AUC 0.64 vs 0.63, top-1 4 of 6
  vs 6 of 6. Per-capability habit tokens are at chance (cell AUC 0.44–0.53).
- **As a feature in reid-1's regression**, self-ID raises the held-out score from 69.2 to 70.7, and from 64.7
  to 69.3 on the distilled students.

## Teacher reasoning traces as prefill (shamith-2)

shamith-2 scored the teachers' reasoning traces, instead of their answers, under the g12 students:
- **With the family mean removed:** cell AUC 0.97, with 7 of 8 true cells ranked first, against 0.77 for
  answers.
- **Raw:** 0.71 against 0.53.

There are caveats: only 6 teachers have traces, and the family mean came from 2 students. No predictor or
private student has used it yet. Run: shamith-2 `prefill-reason-g12`.

## Generated-text fingerprints (john-1)

- **A classifier tells the teachers apart from their own outputs** (TF-IDF): 9-way accuracy 0.85 on answer
  plus reasoning, and 0.59 on the answer alone (chance 0.11). Reasoning traces are the giveaway.
- **Students answer without reasoning traces.** On answer text, the style lift doesn't find the teacher: AUC
  0.54, and 378bfb's lift points to llama405/maverick when its teachers are beam/inkling.
- **With thinking turned on, distilled students still write no traces.** Their lift is the same whatever their
  teachers, so it tells distilled from undistilled, not which teacher. **No-go.** Runs: `teacher-clf`,
  `genfp-public`.

## Weight space (shamith-1, john-3, lawrence-2)

- **Weight changes don't align by teacher.** The change from the base (student minus base) of same-teacher
  d3b383 and fc7a68 has cosine 0.21.
- **They do form tight recipe groups.** Near-identical pairs and groups are 378bfb and 9870ba; d0f25b, 3ebcc2
  and 5ca812; and 627607 and f4d6b9. The gpt-oss pair with identical answer keys is the closest pair.
- **No private student is undistilled:** every change is 0.9–1.7% of the base (shamith-1 `weight-diff-controls`).
- **Token-embedding fingerprint: no-go.** How far each token's embedding moved correlates |r| < 0.11 with
  teachers' token frequencies, and it misranks the public students (john-3 `embed-g12`).
- **The 70B students share one recipe.** They have the exact Llama 3.1 70B Instruct layout. Their changes
  grow from 9a2b75 to fb32c4 to fe289b and point the same way, with cosine 0.70–0.83 (lawrence-2
  `w70-header-inspect`).
- **john-3's verdict:** weights tell which students were trained alike, not on what.

## Label transfer (john-3) and the comparison (reid-1)

The rule copies a public student's answer key to the private students in its weight group:
- **6 near-identical mates** get 0.9 on the key's cells.
- **15 block mates** get 0.6 × key + 0.4 × prior.

It covers 22 private students. Runs: john-3 `weight-groups`; reid-1 `compare-john3-transfer`.

- **It agrees with reid-1's candidate on the main teacher for all 22 students.** It adds the copied student's
  other teachers at 0.6–0.9, where reid-1 gives 0.25–0.4.
- **On public pairs**, dry-run scores for the copy (near-identical / block rule) against reid-1's held-out
  model:

  | Copy | Near-identical / block rule | reid-1 held out |
  | --- | --- | --- |
  | Between students with identical answer keys (397bf0, 5ea7dc) | 98.2 / 94.3 | 67–68 |
  | Same teacher, different training amount (d3b383, fc7a68) | 97.7–97.8 / 96.5 | 82–84 |
  | Different teachers (378bfb, d0f25b) | 44–45 / 46–47 | 59 |

  It pays when group mates share teachers more than about 40% of the time.
- **reid-1's log-prob profiles can't confirm shared teachers,** because they track the recipe.

## Other no-gos (lawrence-2)

- **Shared rare answers** on prompts where teachers disagree are confounded by how often each teacher is right:
  AUC 0.39–0.68 (`shared-answers-audit`).
- **Activation shifts:** g12's common fine-tuning shift dominates, with cosine 0.84–0.91 even between unrelated
  capabilities. gpt-oss reasoning norms are at chance, AUROC 0.30–0.61 (`act-shift-public`).

## Prediction files (none submitted)

| File (server) | Covers | Contents |
| --- | --- | --- |
| `~/agents/reid-1/runs/candidate-selfid-27/predictions.json` | all 43 | Public answer keys. 27 private from log-prob + prior + self-ID, softened. Apertus and 70B on the prior. |
| `~/agents/reid-1/runs/candidate-g12-selfid/predictions.json` | all 43 | Superseded: self-ID for g12 only. |
| `~/agents/john-3/runs/weight-groups/predictions.json` | 22 private | Label transfer; no dry run can check it. |
| `~/agents/john-1/runs/scorer-probe/fallback/predictions.json` | all 43 | Frequency prior (67.9). |

## Caveats

- **The test set is tiny:** 9 public students, of which 2 are bases, 6 are distilled and 1 is an unscored 70B
  model. Several variants were compared on the same students, so the best scores are optimistic.
- **The 9-student column flatters any model using the log-prob features,** because the bases get zero features
  by construction. No private student is undistilled, so the 6-distilled column is the better guide.
