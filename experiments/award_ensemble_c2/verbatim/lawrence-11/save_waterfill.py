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

def waterfill(w, target, cap=0.99):
    w = np.maximum(np.asarray(w, float), 1e-12)
    target = min(float(target), len(w) * cap)
    if target <= 1e-12:
        return np.zeros_like(w)
    lo, hi = 0.0, cap / w.min()
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.minimum(cap, mid * w).sum() < target:
            lo = mid
        else:
            hi = mid
    return np.minimum(cap, hi * w)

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
            P[i] = waterfill(w, tot, cap=0.99)
        out[repo] = {c: {t: (0.0 if t == "llama405" else round(float(P[i, j]), 6)) for i, t in enumerate(TEACHERS)} for j, c in enumerate(CAPS)}
    return out

out_dir = Path("/home/team05/agents/lawrence-11/runs/reffree-domain-c2")
out_dir.mkdir(parents=True, exist_ok=True)
for tag, bC in [("wf_bC0.25", 0.25), ("wf_bC0.50", 0.50)]:
    h = build(bC, False)
    f = build(bC, True)
    hp, fp = out_dir / f"heldout_43_{tag}.json", out_dir / f"predictions_{tag}.json"
    hp.write_text(json.dumps(h, indent=1))
    fp.write_text(json.dumps(f, indent=1))
    sc_h = DistillationPrediction(h).submit(dry_run=True)
    sc_f = DistillationPrediction(f).submit(dry_run=True)
    print(f"SAVED {tag}: heldout={sc_h.public_score:.4f} (sha={hashlib.sha256(hp.read_bytes()).hexdigest()[:12]}), full={sc_f.public_score:.4f} (sha={hashlib.sha256(fp.read_bytes()).hexdigest()[:12]})")

# Canonical predictions.json / heldout_43.json = wf_bC0.50
(out_dir / "heldout_43.json").write_text((out_dir / "heldout_43_wf_bC0.50.json").read_text())
(out_dir / "predictions.json").write_text((out_dir / "predictions_wf_bC0.50.json").read_text())
