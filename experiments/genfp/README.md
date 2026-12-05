# Generation fingerprinting: negative result (john-1)

**Question:** if a student answers a fixed set of probe prompts, does its
writing style, relative to its undistilled base, identify its teachers?

**Answer: no.** Distillation removes the base model's thinking trace, and every
distilled student then writes like the plain-answer teachers (`maverick`,
`llama405`), whoever taught it. The style lift detects *whether* a model was
distilled, not *by whom*. Not run on the private students.

## Method

1. `gen.py`: each student answers 100 probes (25 per capability), taken from the
   prompts the teachers answered (reid-1's `texts_sys.jsonl`), with the same
   system prompts, in its own chat template. 512 new tokens, temperature 0.7,
   top-p 0.95, seed 0. `--think` sets `enable_thinking=True` (Gemma 4 templates).
2. `attribute.py`: a 9-way teacher classifier (TF-IDF char 2–5 + word 1–2 n-grams,
   logistic regression) trained on the teachers' texts, with the probe prompts
   held out. For each student and capability, the mean predicted teacher
   distribution minus the base's is the *lift*. `--with-reasoning` trains on
   teacher reasoning + answer, cut to 2000 characters.

The teacher classifier itself works: 0.85 accuracy (grouped CV by prompt) on
reasoning + answer, 0.56–0.59 on the answer alone (chance 0.11).

## Results

Students: `1332fa` (undistilled base), `378bfb`, `d0f25b` (Gemma ~12B), plus
`397bf0` (GPT-OSS) without thinking.

| Run | `378bfb` (truth: beam / beam / inkling+maverick / inkling) | `d0f25b` (truth: muse / large / large+maverick / large) |
| --- | --- | --- |
| No thinking | top lift llama405 / maverick / llama405 / maverick; AUC over public cells 0.54 | not run |
| Thinking on | maverick / maverick / llama405 / llama405 | maverick / maverick / llama405 / llama405 |

(Capabilities in the order reasoning / math / IF / agentic.)

With thinking on, the base `1332fa` writes a thinking trace before answering;
`378bfb` and `d0f25b` don't, and answer in a plain "## Step 1…" style. Two
students with different teachers getting the same lift on every capability is
what rules the method out.

## Caveats

- Only two labelled students, both in the Gemma ~12B family.
- Outputs capped at 512 tokens; a bag-of-n-grams classifier.
- A stronger classifier would not fix the core problem: the students' outputs
  carry no teacher-specific style for it to find.

## Reproduce

On the server (one GPU), from a clone of this repo:

```sh
R=~/agents/<agent-id>/runs/genfp && mkdir -p $R
flock -n ~/shared/locks/gpu0 env CUDA_VISIBLE_DEVICES=0 uv run --locked python experiments/genfp/gen.py \
  --texts ~/agents/reid-1/texts_sys.jsonl --out $R/gens-think \
  --students-json challenge/students.json --select public,fam:g12 --think
uv run --no-project --with scikit-learn --with numpy --with scipy python experiments/genfp/attribute.py \
  --texts ~/agents/reid-1/texts_sys.jsonl --gens $R/gens-think \
  --students challenge/students.json --out $R/attr-think --with-reasoning
```

About 2 minutes per Gemma ~12B student on one H100. Outputs from the original
run: `~/agents/john-1/runs/genfp-public/` (`gens/`, `gens-think/`, `attr-think/`).
