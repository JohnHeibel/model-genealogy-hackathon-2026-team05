"""Frequency prior, nudged per teacher by evidence from the checkpoint itself (john-2).

    P(T, c) = sigmoid( logit(prior(T, c)) + beta * z_T )

prior(T, c): how often teacher T is used for capability c among the public students (leave-one-out when the student
is public). This is the no-model baseline that scores 67.9 held out.
z_T: one teacher-wide evidence score from the checkpoint (capability evidence is noise in real students, see
GROUND_TRUTH.md), the mean of the available sources, each standardised against a per-teacher null:
    trace    paired preference for T's reasoning traces (tokens 128..1024), mean over capabilities
    ans      paired preference for T's answers (tokens 0..1024), mean over capabilities
    selfid   self-identity prompts minus neutral prompts, best name of T minus the median name
  null_T = mean of the source over public students not trained on T (leave-one-out), sd = pooled over those.
--ref xref subtracts a fixed different-architecture reference from every per-text log-prob before the paired
comparison (gpt-oss-20b; Llama-3.1-70B for oss students). No student's own base, no same-architecture peer.
beta = 0 reproduces the prior. llama405 is 0.

Writes, for each beta: heldout_<tag>.json (public students only, each predicted without its own key, for a dry run)
and full_<tag>.json (all 43; public students get their answer keys from --public-from).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from contrasts import per_text, pref
from reffree import CAPS, TEACHERS, XREF, selfid_feature

HOLD = {"397bf05a", "5ea7dcfd"}


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True)
    ap.add_argument("--trace-texts", required=True)
    ap.add_argument("--trace-scores", required=True)
    ap.add_argument("--ans-texts", required=True)
    ap.add_argument("--ans-scores", required=True)
    ap.add_argument("--selfid-self", default="")
    ap.add_argument("--selfid-neutral", default="")
    ap.add_argument("--sources", default="trace,ans,selfid")
    ap.add_argument("--ref", choices=["none", "xref"], default="none")
    ap.add_argument("--betas", default="0,0.5,1,2")
    ap.add_argument("--public-from", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())["students"]
    pub = [k for k, s in S.items() if s["split"] == "public"]
    srcs = a.sources.split(",")

    def texts(p):
        return {json.loads(line)["uid"]: json.loads(line) for line in Path(p).read_text().splitlines()}

    def dirs(x):
        return [Path(d).expanduser() for d in x.split(",") if d]

    def find(ds, k):
        return next((d / f"{k}.npz" for d in ds if (d / f"{k}.npz").exists()), None)

    def teacher_wide(tx, ds, k, skip):
        f = find(ds, k)
        if f is None:
            return np.full(len(TEACHERS), np.nan)
        x = per_text(f, skip)
        if a.ref == "xref":
            refs = [find(ds, r) for r in XREF.get(S[k]["family"], []) if r != k]
            refs = [per_text(r, skip) for r in refs if r is not None]
            if refs:
                x = {u: v - np.mean([r[u] for r in refs]) for u, v in x.items() if all(u in r for r in refs)}
        with np.errstate(all="ignore"):
            return np.nanmean(pref(x, tx, lambda t: True), 1)

    E = {}
    if "trace" in srcs:
        tt, td = texts(a.trace_texts), dirs(a.trace_scores)
        E["trace"] = {k: teacher_wide(tt, td, k, 128) for k in S}
    if "ans" in srcs:
        at, ad = texts(a.ans_texts), dirs(a.ans_scores)
        E["ans"] = {k: teacher_wide(at, ad, k, 0) for k in S}
    if "selfid" in srcs:
        sd, nd = dirs(a.selfid_self), Path(a.selfid_neutral).expanduser()
        E["selfid"] = {}
        for k in S:
            v = selfid_feature(sd, nd, k)
            E["selfid"][k] = v if v is not None else np.full(len(TEACHERS), np.nan)

    Y = {k: np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float) for k in pub}

    def train_of(k):
        return [q for q in pub if q != k and not (k in HOLD and q in HOLD)] if k in pub else pub

    def z_of(k):
        tr = train_of(k)
        zs = []
        for src, ev in E.items():
            v = ev[k]
            z = np.full(len(TEACHERS), np.nan)
            res = []
            nul = np.zeros(len(TEACHERS))
            for i in range(len(TEACHERS)):
                neg = [ev[q][i] for q in tr if Y[q][i].sum() == 0 and not np.isnan(ev[q][i])]
                nul[i] = np.mean(neg) if neg else np.nan
                res += [x - nul[i] for x in neg]
            sdv = float(np.std(res)) if len(res) > 2 else 1.0
            z = (v - nul) / (sdv + 1e-9)
            zs.append(z)
        with np.errstate(all="ignore"):
            out = np.nanmean(np.array(zs), 0)
        return np.nan_to_num(out)

    def prior_of(k):
        P = np.mean([Y[q] for q in train_of(k)], 0)
        return np.clip(P, 0.01, 0.99)

    # teacher-level check of the evidence (held out): does z rank the true teachers above the others?
    zs, ys = [], []
    for k in pub:
        if Y[k].sum() == 0:
            continue
        z = z_of(k)
        for i, t in enumerate(TEACHERS):
            if t == "llama405":
                continue
            zs.append(z[i])
            ys.append(Y[k][i].sum() > 0)
    print(json.dumps({"sources": srcs, "ref": a.ref, "teacher_presence_auc_heldout": round(auc(zs, ys), 3)}))

    if not a.out:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pubfile = json.loads(Path(a.public_from).read_text()) if a.public_from else {}
    repo_of = {k: next((r for r in pubfile if k in r), S[k]["repo"]) for k in S}
    tag0 = f"{a.ref}_{'-'.join(srcs)}"
    for beta in [float(b) for b in a.betas.split(",")]:
        held, full = {}, {}
        for k in S:
            P, z = prior_of(k), z_of(k)
            g = {c: dict.fromkeys(TEACHERS, 0.0) for c in CAPS}
            for i, t in enumerate(TEACHERS):
                if t == "llama405":
                    continue
                for j, c in enumerate(CAPS):
                    lo = math.log(P[i, j] / (1 - P[i, j])) + beta * z[i]
                    g[c][t] = 1 / (1 + math.exp(-lo))
            if k in pub:
                held[repo_of[k]] = g
                full[repo_of[k]] = pubfile.get(repo_of[k], g)
            else:
                full[repo_of[k]] = g
        tag = f"{tag0}_b{beta:g}"
        (out / f"heldout_{tag}.json").write_text(json.dumps(held))
        (out / f"full_{tag}.json").write_text(json.dumps(full))
        print("wrote", tag)


if __name__ == "__main__":
    main()
