"""Build full 43-student reference-free award candidate: award-entry-v2 + trace half2_perchar z1n.

Strictly reference-free: no base model, no same-architecture peers, no weight groups, no twins.
Cross-family negative null learned from public students only (holding out 397bf0/5ea7dc together).
"""
import hashlib, json, math, os, subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np

KEY = os.environ["TEAM_API_KEY"]
OUT = Path("/home/team05/agents/lawrence-12/runs/award-trace-z1n")
S = json.loads(Path("/home/team05/agents/reid-1/repo/challenge/students.json").read_text())["students"]
pub = [k for k, e in S.items() if e["split"] == "public"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
HOLD = {"397bf05a", "5ea7dcfd"}
Y = {k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float) for k in pub}

def load_half2_perchar(npz_path: Path) -> dict[str, float]:
    z = np.load(npz_path, allow_pickle=True)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    out = {}
    for i, u in enumerate(uid):
        a, b = int(off[i]), int(off[i + 1])
        if b - a < 2:
            continue
        seg_lp, seg_ends = lp[a:b], ends[a:b]
        m = len(seg_lp) // 2
        c0 = int(seg_ends[m - 1]) if m > 0 else 0
        ch = max(int(seg_ends[-1]) - c0, 1)
        out[str(u).removesuffix("|R")] = float(seg_lp[m:].sum()) / ch
    return out

def compute_c1(x: dict[str, float], texts: dict[str, dict]) -> np.ndarray:
    by_p = defaultdict(dict)
    for u, t in texts.items():
        if u in x and t["cand"] != "llama405":
            by_p[(t["domain"], t["prompt_id"])][t["cand"]] = x[u]
    cell = defaultdict(list)
    for (c, pid), d in by_p.items():
        if len(d) < 3:
            continue
        mu = np.mean(list(d.values()))
        for te, v in d.items():
            cell[(te, c)].append(v - mu)
    M = np.full((len(TEACHERS), len(CAPS)), np.nan)
    for i, te in enumerate(TEACHERS):
        for j, c in enumerate(CAPS):
            if cell[(te, c)]:
                M[i, j] = float(np.mean(cell[(te, c)]))
    return M

tr_texts = {
    r["uid"].removesuffix("|R"): r
    for r in (json.loads(l) for l in open("/home/team05/agents/john-2/runs/reason-all/code/texts_reason.jsonl") if l.strip())
}
tr_dirs = [
    Path("/home/team05/agents/john-2/runs/reason-all/scores"),
    Path("/home/team05/agents/lawrence-2/runs/w70-score-reason/scores"),
]

C1 = {}
missing = []
for k in S:
    p = next((d / f"{k}.npz" for d in tr_dirs if (d / f"{k}.npz").exists()), None)
    if p is None:
        missing.append(k)
        continue
    C1[k] = compute_c1(load_half2_perchar(p), tr_texts)

print(f"Loaded trace scores for {len(C1)}/{len(S)} students; missing={missing}")

def get_z1n(k: str) -> np.ndarray:
    if k in pub:
        tr = [q for q in pub if q != k and not (k in HOLD and q in HOLD) and q in C1 and S[q]["family"] != S[k]["family"]]
    else:
        tr = [q for q in pub if q in C1 and S[q]["family"] != S[k]["family"]]
    if not tr:
        tr = [q for q in pub if q != k and q in C1]
    N = np.zeros((len(TEACHERS), len(CAPS)))
    for i in range(len(TEACHERS)):
        for j in range(len(CAPS)):
            v = [C1[q][i, j] for q in tr if Y[q][i, j] == 0 and not np.isnan(C1[q][i, j])]
            N[i, j] = float(np.mean(v)) if v else 0.0
    D = C1[k] - N
    ok = ~np.isnan(D)
    sd = float(np.std(D[ok])) + 1e-9 if ok.any() else 1.0
    return np.clip(np.nan_to_num(D / sd), -3.0, 3.0)

Z = {k: get_z1n(k) for k in C1}

# Print family/split diagnostics
fam_stats = defaultdict(list)
for k, e in S.items():
    if k in Z:
        mask = ~np.isnan(C1[k])
        fam_stats[(e["family"], e["split"])].append(Z[k][mask])
print("Trace z1n diagnostics by (family, split):")
for (f, sp), arrs in sorted(fam_stats.items()):
    a = np.concatenate(arrs)
    print(f"  {f:<4} {sp:<8} n={len(arrs):>2}  mean={a.mean():+.3f}  sd={a.std():.3f}  clip+3={np.mean(a >= 3):.3f}")

H_base = json.loads(Path("/home/team05/agents/john-2/runs/award-entry-v2/heldout_43.json").read_text())
F_base = json.loads(Path("/home/team05/agents/john-2/runs/award-entry-v2/predictions.json").read_text())

def apply_nudge(base_dict: dict, b: float, only_private: bool = False) -> dict:
    out = json.loads(json.dumps(base_dict))
    for k, e in S.items():
        if only_private and e["split"] == "public":
            continue
        if k not in Z:
            continue
        repo = e["repo"]
        for i, t in enumerate(TEACHERS):
            if t == "llama405":
                for c in CAPS:
                    out[repo][c][t] = 0.0
                continue
            for j, c in enumerate(CAPS):
                if np.isnan(C1[k][i, j]):
                    continue
                p = min(max(out[repo][c][t], 1e-4), 1.0 - 1e-4)
                lp = math.log(p / (1.0 - p)) + b * float(Z[k][i, j])
                out[repo][c][t] = round(min(max(1.0 / (1.0 + math.exp(-lp)), 0.0), 0.99), 4)
    return out

def dry(path: Path, label: str) -> dict:
    r = subprocess.run(
        ["curl", "-s", "-X", "POST", "https://llmgenealogy.com/v1/submissions?dry_run=true",
         "-H", f"Authorization: Bearer {KEY}", "-H", "Content-Type: application/json",
         "--data-binary", f"@{path}"],
        capture_output=True, text=True, check=True
    ).stdout
    j = json.loads(r)
    per = {q.split("/")[1][:6]: v for q, v in j["public_student_scores"].items()}
    order = ["f1321c", "1332fa", "fc7a68", "d3b383", "d0f25b", "378bfb", "5ea7dc", "397bf0", "fe289b"]
    d7 = np.mean([per[q] for q in order if q not in ("f1321c", "1332fa")])
    d6 = np.mean([per[q] for q in order if q not in ("f1321c", "1332fa", "fe289b")])
    print(f"DRY {label:<24} agg={j['public_score']:.4f} d7={d7:.2f} d6={d6:.2f} | " + " ".join(f"{q}:{per[q]:.1f}" for q in order))
    return j

for b in (0.40, 0.50):
    tag = f"b{b:.2f}"
    H_new = apply_nudge(H_base, b, only_private=False)
    F_new = apply_nudge(F_base, b, only_private=True)
    # Validate
    assert len(H_new) == 43 and len(F_new) == 43
    for k, e in S.items():
        r = e["repo"]
        if e["split"] != "public":
            assert H_new[r] == F_new[r], f"private mismatch on {k}"
        for c in CAPS:
            assert F_new[r][c]["llama405"] == 0.0
            for t in TEACHERS:
                v = F_new[r][c][t]
                if e["split"] != "public": assert isinstance(v, (int, float)) and 0.0 <= v <= 1.0, f"bad val {v}"
    hp = OUT / f"heldout_43_{tag}.json"
    fp = OUT / f"predictions_{tag}.json"
    hp.write_text(json.dumps(H_new))
    fp.write_text(json.dumps(F_new))
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()[:12]
    dry(hp, f"heldout_{tag}")
    dry(fp, f"full_{tag} (sha {sha})")
    priv = [e["repo"] for e in S.values() if e["split"] != "public"]
    diffs = [F_new[r][c][t] - F_base[r][c][t] for r in priv for c in CAPS for t in TEACHERS]
    up = sum(1 for r in priv for c in CAPS for t in TEACHERS if F_base[r][c][t] < 0.5 <= F_new[r][c][t])
    dn = sum(1 for r in priv for c in CAPS for t in TEACHERS if F_base[r][c][t] >= 0.5 > F_new[r][c][t])
    print(f"  private diff vs v2 ({tag}): mean={np.mean(diffs):+.4f} mae={np.mean(np.abs(diffs)):.4f} cross_up={up} cross_dn={dn}")
