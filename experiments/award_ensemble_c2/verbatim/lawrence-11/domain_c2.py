"""Reference-free domain (capability) attribution via second-half per-char log-prob contrast.

Strictly obeys the non-reference award rule (no own-base model, no same-architecture peers, no twin copying):

    P(T, c) = sigmoid( logit(prior(T, c)) + beta_T * z_T[T] + beta_C * z_C[T, c] )

Why second-half per-char log-prob (`half2_perchar/center`) recovers domain attribution where full-text
mean rank (`mean_s0/rank`) was at chance (0.51):
  1. Opening tokens (first ~50% of response) are dominated by global surface formatting (e.g. Maverick's
     "## Step 1:") that bleeds across all 4 capabilities. Scoring the second half (`v[n//2:]`) isolates
     domain-specific body content.
  2. Per-character log-prob (`sum(lp) / chars`) is tokenizer-invariant across architectures (Gemma,
     GPT-OSS, Apertus, Llama), so a per-(teacher, capability) negative null learned from held-out
     public students (even strictly cross-family) removes intrinsic text-predictability bias cleanly.
  3. Within-prompt centering (`center`) preserves preference magnitudes instead of squashing them to ranks.

Usage (local, answers only):
    python3 experiments/reffree_domain/domain_c2.py \
        --students challenge/students.json \
        --ans-texts challenge/texts_sys.jsonl \
        --ans-scores challenge/scores \
        --beta-T 0.3 --beta-Cs 0,0.25,0.5 \
        --out experiments/reffree_domain/out

Usage (server, combined with john-2's reason-all traces + dry run):
    export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc) GENEALOGY_SERVER_URL=https://llmgenealogy.com
    uv run --locked python experiments/reffree_domain/domain_c2.py \
        --students challenge/students.json \
        --ans-texts challenge/texts_sys.jsonl \
        --ans-scores ~/agents/reid-1/runs/score-public,~/agents/reid-1/runs/score-private,~/agents/lawrence-2/runs/w70-score-answers \
        --trace-texts challenge/texts_reason.jsonl \
        --trace-scores ~/agents/john-2/runs/reason-all,~/agents/lawrence-2/runs/w70-score-reason \
        --beta-T 0.5 --beta-Cs 0,0.25,0.5,0.75 \
        --out ~/agents/lawrence-4/runs/reffree-domain-c2 --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
ACTIVE = [t for t in TEACHERS if t != "llama405"]
CAPS = ["reasoning", "math", "IF", "agentic"]
HOLD = {"397bf05a", "5ea7dcfd"}


def find_npz(dirs: list[Path], key: str) -> Path | None:
    for d in dirs:
        p = d / f"{key}.npz"
        if p.exists():
            return p
    return None


def load_texts(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("cand") in ACTIVE:
            out[t["uid"]] = t
    return out


def compute_c1_half2_perchar(npz_path: Path, texts: dict[str, dict], L: int = 1024) -> np.ndarray:
    """Per-(teacher, cap) within-prompt centered second-half per-character log-prob."""
    z = np.load(npz_path, allow_pickle=True)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    x: dict[str, float] = {}
    for i, u in enumerate(uid):
        u_str = str(u)
        if u_str not in texts:
            continue
        s0, e0 = int(off[i]), min(int(off[i]) + L, int(off[i + 1]))
        n = e0 - s0
        if n < 4:
            continue
        mid = s0 + n // 2
        chars = max(1, int(ends[e0 - 1] - ends[mid]))
        x[u_str] = float(lp[mid:e0].sum() / chars)
    by: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for u, t in texts.items():
        if u in x:
            by[(t["domain"], t["prompt_id"])][t["cand"]].append(x[u])
    R: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (c, _), d in by.items():
        if len(d) < 2:
            continue
        vals = {te: float(np.mean(v)) for te, v in d.items()}
        mu = float(np.mean(list(vals.values())))
        for te, val in vals.items():
            R[(te, c)].append(val - mu)
    return np.array(
        [[float(np.mean(R[(t, c)])) if R[(t, c)] else np.nan for c in CAPS] for t in TEACHERS],
        dtype=float,
    )


def compute_c1_rank(npz_path: Path, texts: dict[str, dict], skip: int = 0, L: int = 1024) -> np.ndarray:
    """Per-(teacher, cap) within-prompt rank of mean token log-prob (matches prior_nudge.py)."""
    z = np.load(npz_path, allow_pickle=True)
    uid, lp, off = z["uid"], z["lp"], z["off"]
    x: dict[str, float] = {}
    for i, u in enumerate(uid):
        u_str = str(u)
        if u_str not in texts:
            continue
        s0, e0 = int(off[i]) + skip, min(int(off[i]) + L, int(off[i + 1]))
        if e0 <= s0:
            continue
        x[u_str] = float(lp[s0:e0].mean())
    by: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for u, t in texts.items():
        if u in x:
            by[(t["domain"], t["prompt_id"])][t["cand"]].append(x[u])
    R: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (c, _), d in by.items():
        if len(d) < 2:
            continue
        ts = sorted(d, key=lambda te: float(np.mean(d[te])))
        for r, te in enumerate(ts):
            R[(te, c)].append(r / (len(ts) - 1) - 0.5)
    return np.array(
        [[float(np.mean(R[(t, c)])) if R[(t, c)] else np.nan for c in CAPS] for t in TEACHERS],
        dtype=float,
    )


def c2_contrast(P: np.ndarray) -> np.ndarray:
    out = np.full_like(P, np.nan)
    for j in range(len(CAPS)):
        with np.errstate(all="ignore"):
            out[:, j] = P[:, j] - np.nanmean(np.delete(P, j, axis=1), axis=1)
    return out


def auc(s: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    sa, ya = np.asarray(s, float), np.asarray(y, bool)
    ok = ~np.isnan(sa)
    sa, ya = sa[ok], ya[ok]
    if ya.all() or (~ya).all():
        return float("nan")
    pos, neg = sa[ya], sa[~ya]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--ans-texts", required=True)
    ap.add_argument("--ans-scores", required=True, help="comma-separated dirs with answer .npz files")
    ap.add_argument("--trace-texts", default="", help="optional reasoning trace jsonl (for z_T)")
    ap.add_argument("--trace-scores", default="", help="optional comma-separated dirs with trace .npz files")
    ap.add_argument("--beta-T", type=float, default=0.5, help="weight on teacher-wide z_T")
    ap.add_argument("--beta-Cs", default="0,0.25,0.5,0.75", help="comma-separated weights on domain z_C")
    ap.add_argument("--cross-family-null", action="store_true", help="exclude same-family public students from z_C null")
    ap.add_argument("--out", default="", help="output directory for heldout_*.json and full_*.json")
    ap.add_argument("--dry-run", action="store_true", help="submit heldout_*.json to dry-run endpoint")
    a = ap.parse_args()

    S = json.loads(Path(a.students).read_text())["students"]
    pub = [k for k, e in S.items() if e["split"] == "public"]
    Y = {k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float) for k in pub}

    ans_texts = load_texts(Path(a.ans_texts))
    ans_dirs = [Path(d).expanduser() for d in a.ans_scores.split(",") if d]

    C1_dom: dict[str, np.ndarray] = {}
    E_T: dict[str, np.ndarray] = {}

    use_traces = bool(a.trace_texts and a.trace_scores)
    trace_texts = load_texts(Path(a.trace_texts)) if use_traces else {}
    trace_dirs = [Path(d).expanduser() for d in a.trace_scores.split(",") if d] if use_traces else []

    for k in S:
        af = find_npz(ans_dirs, k)
        if af is not None:
            C1_dom[k] = compute_c1_half2_perchar(af, ans_texts)
        if use_traces:
            tf = find_npz(trace_dirs, k)
            if tf is not None:
                with np.errstate(all="ignore"):
                    E_T[k] = np.nanmean(compute_c1_rank(tf, trace_texts, skip=128), axis=1)
        elif af is not None:
            with np.errstate(all="ignore"):
                E_T[k] = np.nanmean(compute_c1_rank(af, ans_texts, skip=0), axis=1)

    def train_of(k: str) -> list[str]:
        return [q for q in pub if q != k and not (k in HOLD and q in HOLD)] if k in pub else pub

    def prior_of(k: str) -> np.ndarray:
        P = np.mean([Y[q] for q in train_of(k)], axis=0)
        return np.clip(P, 0.01, 0.99)

    def zT_of(k: str) -> np.ndarray:
        if k not in E_T:
            return np.zeros(len(TEACHERS))
        tr = [q for q in train_of(k) if q in E_T]
        nul = np.full(len(TEACHERS), np.nan)
        res: list[float] = []
        for i in range(len(TEACHERS)):
            neg = [E_T[q][i] for q in tr if Y[q][i].sum() == 0 and not np.isnan(E_T[q][i])]
            if neg:
                nul[i] = float(np.mean(neg))
                res.extend(v - nul[i] for v in neg)
        sd = float(np.std(res)) if len(res) > 2 else 1.0
        z = (E_T[k] - nul) / (sd + 1e-9)
        return np.clip(np.nan_to_num(z), -3.0, 3.0)

    def zC_of(k: str) -> np.ndarray:
        if k not in C1_dom:
            return np.zeros((len(TEACHERS), len(CAPS)))
        tr = [q for q in train_of(k) if q in C1_dom]
        if a.cross_family_null:
            tr_cf = [q for q in tr if S[q]["family"] != S[k]["family"]]
            if tr_cf:
                tr = tr_cf
        N = np.zeros((len(TEACHERS), len(CAPS)))
        for i in range(len(TEACHERS)):
            for j in range(len(CAPS)):
                vals = [C1_dom[q][i, j] for q in tr if Y[q][i, j] == 0 and not np.isnan(C1_dom[q][i, j])]
                N[i, j] = float(np.mean(vals)) if vals else 0.0
        res: list[float] = []
        for q in tr:
            Dq = c2_contrast(C1_dom[q] - N)
            for i in range(len(TEACHERS)):
                for j in range(len(CAPS)):
                    if Y[q][i, j] == 0 and not np.isnan(Dq[i, j]):
                        res.append(float(Dq[i, j]))
        sd = float(np.std(res)) if len(res) > 2 else 1.0
        Dk = c2_contrast(C1_dom[k] - N)
        return np.clip(np.nan_to_num(Dk / (sd + 1e-9)), -3.0, 3.0)

    pub_scored = [k for k in pub if k in C1_dom]
    pub_dist = [k for k in pub_scored if Y[k].sum() > 0]
    src_label = "trace128" if use_traces else "ans"
    print(f"z_T source: {src_label} (scored {len(E_T)}/43) | z_C source: half2_perchar (scored {len(C1_dom)}/43) | cf_null={a.cross_family_null}")

    # Precompute zT and zC for all students
    ZT = {k: zT_of(k) for k in S}
    ZC = {k: zC_of(k) for k in S}

    # Check partial-teacher C2 AUC on distilled public students
    c2_s, c2_y = [], []
    for k in pub_dist:
        for i, t in enumerate(TEACHERS):
            if t == "llama405":
                continue
            if 0 < Y[k][i].sum() < len(CAPS):
                c2_s.extend(ZC[k][i])
                c2_y.extend(Y[k][i])
    print(f"Held-out partial-teacher C2 AUC (z_C): {auc(c2_s, c2_y):.3f} (n={len(c2_y)} cells)")

    out_dir = Path(a.out) if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if a.dry_run:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from genealogy.submissions import DistillationPrediction  # noqa: E402

    for bC in [float(x) for x in a.beta_Cs.split(",")]:
        held_grid: dict[str, dict] = {}
        full_grid: dict[str, dict] = {}
        p_all, y_all, p_dist, y_dist = [], [], [], []
        for k, e in S.items():
            P0 = prior_of(k)
            g = {c: dict.fromkeys(TEACHERS, 0.0) for c in CAPS}
            for i, t in enumerate(TEACHERS):
                if t == "llama405":
                    continue
                for j, c in enumerate(CAPS):
                    lo = math.log(P0[i, j] / (1.0 - P0[i, j])) + a.beta_T * ZT[k][i] + bC * ZC[k][i, j]
                    p = 1.0 / (1.0 + math.exp(-lo))
                    g[c][t] = round(p, 6)
                    if k in pub_scored:
                        p_all.append(p)
                        y_all.append(Y[k][i, j])
                    if k in pub_dist:
                        p_dist.append(p)
                        y_dist.append(Y[k][i, j])
            if e["split"] == "public":
                held_grid[e["repo"]] = g
                key_lab, tok = e["labels"], e["tokens"]
                full_grid[e["repo"]] = {
                    c: {t: {"mean": tok[c][t], "variance": 0.0} if key_lab[c][t] else 0.0 for t in TEACHERS}
                    for c in CAPS
                }
            else:
                full_grid[e["repo"]] = g

        b_all = float(np.mean((np.array(p_all) - np.array(y_all)) ** 2))
        b_dist = float(np.mean((np.array(p_dist) - np.array(y_dist)) ** 2))
        line = (
            f"beta_T={a.beta_T:.2f} beta_C={bC:.2f} | "
            f"pub_scored AUC={auc(p_all, y_all):.3f} Brier={b_all:.4f} | "
            f"pub_dist AUC={auc(p_dist, y_dist):.3f} Brier={b_dist:.4f}"
        )
        if a.dry_run:
            scores = DistillationPrediction(held_grid).submit(dry_run=True)
            line += f" | DRY_RUN={scores.public_score:.2f}"
        print(line)

        if out_dir:
            cf_tag = "_cf" if a.cross_family_null else ""
            tag = f"{src_label}_bT{a.beta_T:g}_bC{bC:g}{cf_tag}"
            (out_dir / f"heldout_{tag}.json").write_text(json.dumps(held_grid, indent=1))
            (out_dir / f"full_{tag}.json").write_text(json.dumps(full_grid, indent=1))


if __name__ == "__main__":
    main()
