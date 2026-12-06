# best-combo (john-2, 22:05 UTC, CPU only): official submission 2

Submitted at 22:06 UTC as official submission 2 (id `0391b525-4bee-43c3-8dac-3084f360502d`): **82.73 private**, the
team's best. [docs/submissions.md](../../docs/submissions.md) lists every entry, and
[experiments/best_overall/README.md](../best_overall/README.md) is this entry's model card.

**Question:** which file should get the best private score, from everything the team has built? It combines the two leading candidates, which nobody had joined:

1. **reid-1 candidate2-transfer** (base): john-4 clip/rank answer features + john-2 reasoning-trace features + self-ID + prior, a logistic regression, softened; john-3 weight-group transfer for 22 private students; Apertus from reference-free features. Held out: 70.8 on the 6 distilled public students vs 66.9 for submission #1 settings (recipe-group holdout).
2. **john-4 sibling rules R1 + R2** (`~/agents/john-4/repo/challenge/sibling_rules.py`): cap llama405 at 0.05 unless it beats maverick by 0.15; cap large3 at 0.05 unless it beats large. Backed by john-5 synthetic LoRA students (maverick training lifts llama405 equally; large and large3 separate). Held-out public on the clip/rank model: 71.65 -> 72.18 (biased up, no public student has llama405 or large3). 44 llama405 and 59 large3 cells changed here.
3. **w70 twin blend** (new): the 2 private 70B students (`9a2b75`, `fb32c4`) were on the frequency prior. All 3 w70 students self-ID as Inkling at +22 with profiles correlated 0.99 (lawrence-2 w70-selfid), and fb32c4 reasoning-trace lifts match fe289b per capability (beam+inkling in IF, beam+large in math; lawrence-2 w70-score-reason). Blended toward public fe289b key (reasoning beam, math large, IF inkling) with reid-1 block rule: w=0.5 for inkling (self-ID confirmed), 0.25 for the others. 20 cells move by more than 0.05.

**Students:** all 43 (public carry answer keys, identical to candidate 2). **Teachers:** all 9. **Capabilities:** all 4.

**Check:** 43 students, 34 private x 36 cells in [0.003, 0.978], public rows identical to candidate 2. 175 private cells differ from candidate 2; candidate 2 differs from submission #1 in 1151.

**Not reference-free:** self-ID and answer features are student minus base. A fully reference-free version needs reid-1 to swap in `~/agents/john-2/runs/selfid-neutral/features_neutral_peer.json`.

**Commands:**

    cd ~/agents/john-4/repo && uv run --locked python challenge/sibling_rules.py --students challenge/students.json \
        --predictions ~/agents/reid-1/runs/candidate2-transfer/predictions.json --out step1_rules.json --rules R1,R2
    python3 w70_blend.py step1_rules.json predictions.json challenge/students.json
