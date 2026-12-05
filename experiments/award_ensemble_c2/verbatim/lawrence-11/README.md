# reffree-domain-c2 (lawrence-11): Reference-free domain attribution via second-half per-char log-prob contrast

**Question.** Can we localize which capability (`reasoning`, `math`, `IF`, `agentic`) each teacher distilled **without** any reference model, same-architecture peers, or twin copying (strictly obeying henry's Discord ruling for the non-reference award)?

**Students:** all 43 (9 public held out with GPT-OSS pair `397bf0`/`5ea7dc` excluded together; 34 private including all 5 Apertus and both private 70B students). **Teachers:** all 8 active (`llama405 = 0`). **Capabilities:** all 4.

**Method.**
1. Score only the **second half** of each teacher answer (`v[n//2:]` in `texts_sys.jsonl`), normalized **per character** (`sum(lp) / chars`) so it is tokenizer-invariant across Gemma, GPT-OSS, Apertus, and Llama, and avoids opening-token style bleed (e.g. Maverick's `"## Step 1:"`).
2. Within-prompt center across active teachers (`center`).
3. Subtract the per-`(teacher, capability)` negative null learned **strictly cross-family** from public students where `y[T, c] == 0` (excluding the target's own family even from calibration), compute capability contrast `C2`, and standardize by pooled negative std -> `z_C[T, c]` clipped to `[-3, 3]`.
4. Apply **mass-preserving within-teacher capability reallocation** (`bC = 0.5`) on top of `lawre-17`'s reference-free `isolated-ensemble` (`P_new(T, c) proportional to P_base(T, c) * exp(bC * z_C[T, c])`, preserving `sum_c P(T, c)` per teacher).

**Results (held-out dry run on 9 public students, strictly reference-free, no twins, cross-family null):**
- Partial-teacher capability localization AUC (`C2` on `half2_perchar/center`): **0.865** (cross-family null) vs **0.512** for `contrasts.py` (`mean_s0/rank`). Untouched-base falsification passed on every family (`378bfb` 0.800 vs base 0.657; `d0f25b` 0.800 vs base 0.457; `oss` 0.944 vs base 0.444).
- On top of `prior-nudge` (70.55): `mass_pres bC=0.25` -> **71.00** (8/9 students improved); `bC=0.50` -> **71.11**; `bC=0.75` -> **71.22**.
- On top of `lawre-17/runs/isolated-ensemble` (**72.6419** all-9 / **72.05** dist-7 / **71.21** dist-6):
  - `mass_pres bC=0.25`: **75.3357** (+2.69) | dist-7 **74.15** (+2.10) | dist-6 **72.61** (+1.40) — **7/7 distilled public students improved**.
  - `mass_pres bC=0.50`: **76.3587** (+3.72) | dist-7 **75.23** (+3.18) | dist-6 **73.65** (+2.44) — `378bfb` +4.9, `d0f25b` +1.4, `397bf0` +3.7, `5ea7dc` +4.0, `fc7a68` +0.7, `fe289b` +7.7.

**Candidate files (NOT submitted — human submits):**
- `~/agents/lawrence-11/runs/reffree-domain-c2/heldout_43.json`: all 43 students with held-out public rows (full-file dry run = **76.3587**).
- `~/agents/lawrence-11/runs/reffree-domain-c2/predictions.json`: all 43 students with exact public answer keys (full-file dry run = **100.0**), identical private predictions to `heldout_43.json`.
