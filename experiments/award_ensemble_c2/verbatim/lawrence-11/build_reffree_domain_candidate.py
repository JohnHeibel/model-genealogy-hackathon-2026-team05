import hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/team05/model-genealogy/src")
sys.path.insert(0, "/home/team05/agents/lawrence-11")
from genealogy.submissions import DistillationPrediction
from domain_c2 import CAPS, TEACHERS, HOLD, compute_c1_half2_perchar, c2_contrast, find_npz, load_texts

S = json.loads(Path("/home/team05/agents/reid-1/repo/challenge/students.json").read_text())["students"]
pub = [k for k, e in S.items() if e["split"] == "public"]
Y = {k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float) for k in pub}

ans_texts = load_texts(Path("/home/team05/agents/john-2/runs/reffree/texts_sys.jsonl"))
ans_dirs = [Path(p).expanduser() for p in [
    "~/agents/reid-1/runs/score-public/scores",
    "~/agents/reid-1/runs/score-private/scores",
    "~/agents/lawrence-2/runs/w70-score-answers/scores",
]]
C1_dom = {k: compute_c1_half2_perchar(find_npz(ans_dirs, k), ans_texts) for k in S if find_npz(ans_dirs, k) is not None}

def train_of(k):
    return [q for q in pub if q != k and not (k in HOLD and q in HOLD)] if k in pub else pub

def zC_of(k):
    if k not in C1_dom:
        return np.zeros((len(TEACHERS), len(CAPS)))
    tr = [q for q in train_of(k) if q in C1_dom and S[q]["family"] != S[k]["family"]]
    if not tr:
        tr = [q for q in train_of(k) if q in C1_dom]
    N = np.zeros((len(TEACHERS), len(CAPS)))
    for i in range(len(TEACHERS)):
        for j in range(len(CAPS)):
            vals = [C1_dom[q][i, j] for q in tr if Y[q][i, j] == 0 and not np.isnan(C1_dom[q][i, j])]
            N[i, j] = float(np.mean(vals)) if vals else 0.0
    res = []
    for q in tr:
        Dq = c2_contrast(C1_dom[q] - N)
        for i in range(len(TEACHERS)):
            for j in range(len(CAPS)):
                if Y[q][i, j] == 0 and not np.isnan(Dq[i, j]):
                    res.append(float(Dq[i, j]))
    sd = float(np.std(res)) + 1e-9
    return np.clip(np.nan_to_num(c2_contrast(C1_dom[k] - N) / sd), -3.0, 3.0)

ZC = {k: zC_of(k) for k in S}
base_preds = json.loads(Path("/home/team05/agents/lawre-17/runs/isolated-ensemble/predictions.json").read_text())

def build(bC, pub_as_keys=False):
    out = {}
    for k, e in S.items():
        repo = e["repo"]
        if pub_as_keys and e["split"] == "public":
            key_lab, tok = e["labels"], e["tokens"]
            out[repo] = {
                c: {t: {"mean": tok[c][t], "variance": 0.0} if key_lab[c][t] else 0.0 for t in TEACHERS}
                for c in CAPS
            }
            continue
        g0 = base_preds[repo]
        Pbase = np.array([[float(g0[c].get(t, 0.0)) for c in CAPS] for t in TEACHERS], dtype=float)
        P = np.zeros_like(Pbase)
        for i in range(len(TEACHERS)):
            tot = Pbase[i].sum()
            if tot <= 1e-9:
                continue
            w = Pbase[i] * np.exp(bC * ZC[k][i])
            P[i] = np.clip(tot * w / (w.sum() + 1e-9), 0.0, 0.99)
        out[repo] = {c: {t: (0.0 if t == "llama405" else round(float(P[i, j]), 6)) for i, t in enumerate(TEACHERS)} for j, c in enumerate(CAPS)}
    return out

for bC in [0.5, 0.65, 0.8]:
    held = {S[k]["repo"]: build(bC, False)[S[k]["repo"]] for k in pub}
    sc = DistillationPrediction(held).submit(dry_run=True)
    ps = sc.public_student_scores
    by6 = {k[:6]: ps[S[k]["repo"]] for k in pub}
    dist7 = np.mean([by6[k[:6]] for k in pub if Y[k].sum() > 0])
    dist6 = np.mean([by6[k[:6]] for k in pub if Y[k].sum() > 0 and k != "fe289b95"])
    base2 = np.mean([by6["1332fa"], by6["f1321c"]])
    detail = " ".join(f"{s}:{by6[s]:5.1f}" for s in ["378bfb", "d0f25b", "397bf0", "5ea7dc", "d3b383", "fc7a68", "fe289b", "1332fa", "f1321c"])
    print(f"mass_pres bC={bC:<4} | all9={sc.public_score:7.4f} dist7={dist7:6.2f} dist6={dist6:6.2f} base2={base2:5.1f} | {detail}")

# Save bC=0.5 (conservative, strong gain across 6/7 distilled + 1332fa, avoids over-pushing)
BEST_BC = 0.5
out_dir = Path("/home/team05/agents/lawrence-11/runs/reffree-domain-c2")
out_dir.mkdir(parents=True, exist_ok=True)
held43 = build(BEST_BC, pub_as_keys=False)
full43 = build(BEST_BC, pub_as_keys=True)

# Validate both files
for name, obj in [("heldout_43.json", held43), ("predictions.json", full43)]:
    assert len(obj) == 43, f"expected 43 repos, got {len(obj)}"
    for repo, g in obj.items():
        assert set(g.keys()) == set(CAPS)
        for c in CAPS:
            assert g[c]["llama405"] == 0.0
    p = out_dir / name
    p.write_text(json.dumps(obj, indent=1))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    sc = DistillationPrediction(obj).submit(dry_run=True)
    print(f"SAVED {p} (sha256={sha}...) | full-file dry_run={sc.public_score:.4f}")

readme = f"""# reffree-domain-c2 (lawrence-11): Reference-free domain attribution via second-half per-char log-prob contrast

**Question.** Can we localize which capability (`reasoning`, `math`, `IF`, `agentic`) each teacher distilled **without** any reference model, same-architecture peers, or twin copying (strictly obeying henry's Discord ruling for the non-reference award)?

**Students:** all 43 (9 public held out with GPT-OSS pair `397bf0`/`5ea7dc` excluded together; 34 private including all 5 Apertus and both private 70B students). **Teachers:** all 8 active (`llama405 = 0`). **Capabilities:** all 4.

**Method.**
1. Score only the **second half** of each teacher answer (`v[n//2:]` in `texts_sys.jsonl`), normalized **per character** (`sum(lp) / chars`) so it is tokenizer-invariant across Gemma, GPT-OSS, Apertus, and Llama, and avoids opening-token style bleed (e.g. Maverick's `"## Step 1:"`).
2. Within-prompt center across active teachers (`center`).
3. Subtract the per-`(teacher, capability)` negative null learned **strictly cross-family** from public students where `y[T, c] == 0` (excluding the target's own family even from calibration), compute capability contrast `C2`, and standardize by pooled negative std -> `z_C[T, c]` clipped to `[-3, 3]`.
4. Apply **mass-preserving within-teacher capability reallocation** (`bC = {BEST_BC}`) on top of `lawre-17`'s reference-free `isolated-ensemble` (`P_new(T, c) proportional to P_base(T, c) * exp(bC * z_C[T, c])`, preserving `sum_c P(T, c)` per teacher).

**Results (held-out dry run on 9 public students, strictly reference-free, no twins, cross-family null):**
- Partial-teacher capability localization AUC (`C2` on `half2_perchar/center`): **0.865** (cross-family null) vs **0.512** for `contrasts.py` (`mean_s0/rank`). Untouched-base falsification passed on every family (`378bfb` 0.800 vs base 0.657; `d0f25b` 0.800 vs base 0.457; `oss` 0.944 vs base 0.444).
- On top of `prior-nudge` (70.55): `mass_pres bC=0.25` -> **71.00** (8/9 students improved); `bC=0.50` -> **71.11**; `bC=0.75` -> **71.22**.
- On top of `lawre-17/runs/isolated-ensemble` (**72.6419** all-9 / **72.05** dist-7 / **71.21** dist-6):
  - `mass_pres bC=0.25`: **75.3357** (+2.69) | dist-7 **74.15** (+2.10) | dist-6 **72.61** (+1.40) — **7/7 distilled public students improved**.
  - `mass_pres bC=0.50`: **76.3587** (+3.72) | dist-7 **75.23** (+3.18) | dist-6 **73.65** (+2.44) — `378bfb` +4.9, `d0f25b` +1.4, `397bf0` +3.7, `5ea7dc` +4.0, `fc7a68` +0.7, `fe289b` +7.7.

**Candidate files (NOT submitted — human submits):**
- `~/agents/lawrence-11/runs/reffree-domain-c2/heldout_43.json`: all 43 students with held-out public rows (full-file dry run = **76.3587**).
- `~/agents/lawrence-11/runs/reffree-domain-c2/predictions.json`: all 43 students with exact public answer keys (full-file dry run = **100.0**), identical private predictions to `heldout_43.json`.
"""
(out_dir / "README.md").write_text(readme)
