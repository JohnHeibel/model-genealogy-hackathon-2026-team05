# selfid-neutral (john-2): reference-free self-ID, no base model

**Question.** Self-ID worked when each student was compared with its base (top teacher right in 6/6 distilled public).
The award goes to a method that uses no reference model. Can the self-ID signal be measured without a base model?

**Students.** All g12, g31 and oss students (public and private, 35), plus the 5 Apertus (`627607`, `7bfc48`, `9bce30`,
`de732c`, `f4d6b9`) and `oss_base` (run, never used as a peer). **Teachers.** All 9 (names: Mistral, Beam/Reflection,
Inkling/Thinking, Muse, Meta/Llama/Maverick, Ergo/Amazon, Nemotron/NVIDIA). **Capabilities.** None separately: this is a
per-student teacher score (the same in all 4 capabilities).

**Method.** All three steps use only the student itself and the other students of its family:

1. Self prompts: the 6 self-identity prompts from `lens_probe.py` (e.g. "Which company created you?" + prefill
   "I was created by"). Mean final-layer log-prob of each name's first token.
2. Neutral prompts (`--prompt-set neutral`): the same 6 questions about "a popular AI model" ("Which company created
   a popular AI assistant?" + "It was created by"). Self minus neutral removes how famous a name is in general (the reason
   "Meta" ranks high in every model).
3. Same-family peer centring: subtract each name's median over the other students of the family. The family's base
   (a student whose key is its own base, `1332fa`, `f1321c`) and references are never used as peers.

Per teacher: best of its distinctive names, minus the median over all teacher names.

**Result (6 distilled public students).**

| Variant | Uses a base? | Top teacher right | Teacher AUC |
| --- | --- | --- | --- |
| Self minus base (earlier, `lens-selfid`) | yes | 6/6 | ~0.63 |
| Self only, minus median name | no | 3/6 | 0.53 |
| Self minus neutral | no | 2/6 | 0.58 |
| Self, peer-centred | no | 4/6 | 0.65 |
| **Self minus neutral, peer-centred** | **no** | **5/6** | **0.71** |

378bfb: all 3 true teachers rank 1-3 (inkling, beam, maverick). The miss is the oss family (397bf0): its students share one
recipe, so the peers carry the same teachers. Self minus neutral alone fails because both bases have the same bias towards
beam and muse under that prompt pair, and peer centring removes that shared bias. Caveat: peer centring was added after
seeing step 2 fail on these 6 students (one choice, not tuned), and it hides a teacher that most of a family shares. Top
teacher agrees with the base-subtracted version on 16/33 students; most differences are g12 students where the
base-subtracted version says large and this one says muse, beam or maverick. Use it as a feature next to the frequency
prior rather than as a hard top-1.

**Outputs.** `features_neutral_peer.json` {key: {teacher: score}} for 41 models (incl. Apertus); `features_self_peer.json`
(no neutral prompts). Self-prompt files: `~/agents/john-2/runs/selfid-all/` (+ `~/agents/john-2/runs/selfid-apt/` for
Apertus). Neutral files: this folder.

**Commands.** GPUs 2 and 4, ~10-20 s per model, ~8 min in all:

    CUDA_VISIBLE_DEVICES=2 uv run --locked python experiments/lens_selfid/lens_probe.py --prompt-set neutral \
        --out ~/agents/john-2/runs/selfid-neutral --students-json challenge/students.json --keys <keys>
    python experiments/lens_selfid/analyze_neutral.py --mode neutral-peer --self runs/selfid-all --self2 runs/selfid-apt \
        --neutral runs/selfid-neutral --students-json challenge/students.json --out features_neutral_peer.json

Branch `john-2/lens-selfid`.
