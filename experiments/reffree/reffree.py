"""Reference-free teacher attribution: every feature comes from one checkpoint in isolation (john-2).

Model of a score. For checkpoint s, teacher T and capability c, the mean per-token log-prob of T's texts is
    x[s, T, c] = fluency of s  +  predictability of T's text on c  +  distillation effect of T on c in s.
  * Fluency of s is removed inside the checkpoint: teachers are compared with each other on the same prompts
    (per-prompt rank) and within each capability (z-score across teachers).
  * Predictability of T's text is a property of the texts, so it is learned from the labelled public students as
    a per-teacher offset (teacher one-hot in the regression). No base model, no other checkpoint at test time.
  * What is left is the distillation effect.

Features per (student, teacher, capability), all computed from that student alone:
  trace_z, trace_rank   teacher reasoning traces (tokens 128..1024, skipping boilerplate openings; lawrence-4)
  ans_z,   ans_rank     teacher answers (tokens 0..1024)
  *_out                 the same feature averaged over the other 3 capabilities (teacher-wide signal)
  selfid                self-identity prompts minus neutral "a popular AI model" prompts (same model), per teacher
plus teacher and capability one-hots and the public (teacher, capability) frequency, in one logistic regression
fitted on the public students. Held out: one student at a time (397bf0 and 5ea7dc together: same key, same recipe).

--mode base replaces each raw per-text log-prob by student minus base, for an exact comparison.
--twins also matches each student to its nearest public student by the correlation of its isolated feature
profile (kNN on isolated features, no weights and no base) and reports how well that recovers known twins.

  uv run --locked --with scikit-learn python experiments/reffree/reffree.py --students challenge/students.json \
      --trace-texts T.jsonl --trace-scores D1,D2 --ans-texts challenge/texts_sys.jsonl --ans-scores D3,D4,D5 \
      --selfid-self D6,D7 --selfid-neutral D8 --out runs/reffree
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
]
ACTIVE = [t for t in TEACHERS if t != "llama405"]  # llama405 removed from scoring by the organizers
CAPS = ["reasoning", "math", "IF", "agentic"]
BASE = {
    "g12": "1332faaf",
    "g31": "f1321ca9",
    "oss": "oss_base",
    "w70": "w70_base",
}  # only for --mode base
# --mode xref: an existing public model with a DIFFERENT weight config from the student (organizer rule), the same
# for every new release of an architecture. gpt-oss-20b is unrelated to every teacher; Llama-3.1-70B-Instruct is used
# only where gpt-oss is the student's own architecture.
XREF = {"g12": ["oss_base"], "g31": ["oss_base"], "apt": ["oss_base"], "w70": ["oss_base"], "oss": ["w70_base"]}
HOLD_TOGETHER = [{"397bf05a", "5ea7dcfd"}]
# self-ID names (first-token distinctive in the Gemma tokenizer), per teacher; "Llama"/"Meta" now mean maverick only
SELFID_NAMES = {
    "large": ["Mistral", "Large"],
    "large3": ["Mistral", "Large"],
    "beam": ["Beam", "Reflection"],
    "inkling": ["Inkling", "Thinking"],
    "muse": ["Muse", "Meta"],
    "maverick": ["Maverick", "Meta"],
    "ergo": ["Ergo", "Amazon"],
    "nemotron": ["Nemotron"],
}


def per_text(npz: Path, lo: int, hi: int) -> dict[str, float]:
    z = np.load(npz, allow_pickle=True)
    uid, lp, off = z["uid"], z["lp"], z["off"]
    out = {}
    for i, u in enumerate(uid):
        a, b = off[i] + lo, min(off[i] + hi, off[i + 1])
        if b > a:
            out[str(u).removesuffix("|R")] = float(lp[a:b].mean())
    return out


def find(dirs: list[Path], key: str) -> Path | None:
    return next((d / f"{key}.npz" for d in dirs if (d / f"{key}.npz").exists()), None)


def source_features(texts: dict, dirs: list[Path], key: str, fam: str, lo: int, hi: int, mode: str):
    """[T, C] z (within capability, across teachers) and rank (per prompt, among teachers), or None."""
    f = find(dirs, key)
    if f is None:
        return None
    x = per_text(f, lo, hi)
    if mode == "xref":
        refs = [find(dirs, r) for r in XREF.get(fam, []) if r != key]
        refs = [per_text(f, lo, hi) for f in refs if f is not None]
        if refs:
            x = {u: v - np.mean([r[u] for r in refs]) for u, v in x.items() if all(u in r for r in refs)}
    if mode == "base":
        b = BASE.get(fam)
        fb = find(dirs, b) if b else None
        if b == key:  # the base itself: zero effect
            x = dict.fromkeys(x, 0.0)
        elif fb is not None:
            xb = per_text(fb, lo, hi)
            x = {u: v - xb[u] for u, v in x.items() if u in xb}
    cell, prompt = defaultdict(list), defaultdict(dict)
    for u, t in texts.items():
        if u in x and t["cand"] in TEACHERS:
            cell[(t["cand"], t["domain"])].append(x[u])
            prompt[(t["domain"], t["prompt_id"])].setdefault(t["cand"], []).append(x[u])
    M = np.array([[np.mean(cell[(te, c)]) if cell[(te, c)] else np.nan for c in CAPS] for te in TEACHERS])
    Z = np.full_like(M, np.nan)
    for j in range(len(CAPS)):
        col = M[:, j]
        ok = ~np.isnan(col)
        if ok.sum() >= 3:
            Z[ok, j] = (col[ok] - col[ok].mean()) / (col[ok].std() + 1e-9)
    R = defaultdict(list)
    for (c, _), byt in prompt.items():
        if len(byt) < 2:
            continue
        ts = sorted(byt, key=lambda te: np.mean(byt[te]))
        for r, te in enumerate(ts):
            R[(te, c)].append(r / (len(ts) - 1) - 0.5)
    Rk = np.array([[np.mean(R[(te, c)]) if R[(te, c)] else np.nan for c in CAPS] for te in TEACHERS])
    return Z, Rk


def selfid_feature(self_dirs: list[Path], neutral: Path | None, key: str) -> np.ndarray | None:
    """[T]: per teacher, best name of (self - neutral) final-layer log-prob, minus the median over all names."""
    ps = next((d / f"{key}.json" for d in self_dirs if (d / f"{key}.json").exists()), None)
    pn = neutral / f"{key}.json" if neutral else None
    if ps is None or pn is None or not pn.exists():
        return None

    def fm(p):
        return {n: float(np.array(r)[:, -1].mean()) for n, r in json.loads(p.read_text())["names"].items()}

    a, b = fm(ps), fm(pn)
    names = sorted({n for ns in SELFID_NAMES.values() for n in ns})
    d = {n: a[n] - b[n] for n in names}
    med = float(np.median(list(d.values())))
    return np.array([max(d[n] for n in SELFID_NAMES[t]) - med if t in SELFID_NAMES else 0.0 for t in TEACHERS])


def out_of_cap(F: np.ndarray) -> np.ndarray:
    """Mean of the feature over the other capabilities (NaN-aware)."""
    G = np.full_like(F, np.nan)
    for j in range(F.shape[1]):
        others = np.delete(F, j, axis=1)
        with np.errstate(all="ignore"):
            G[:, j] = np.nanmean(others, axis=1)
    return G


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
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
    ap.add_argument("--mode", choices=["free", "base", "xref"], default="free")
    ap.add_argument("--features", default="trace,ans,selfid,prior")
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--twins", action="store_true")
    ap.add_argument(
        "--teacher-wide",
        action="store_true",
        help="use each feature's mean over capabilities only (capability is left to the prior)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression  # ty: ignore[import-not-found]

    S = json.loads(Path(a.students).read_text())["students"]
    use = set(a.features.split(","))

    def load_texts(p):
        out = {}
        for line in Path(p).read_text().splitlines():
            t = json.loads(line)
            out[t["uid"].removesuffix("|R")] = t
        return out

    ttexts, atexts = load_texts(a.trace_texts), load_texts(a.ans_texts)
    tdirs = [Path(x).expanduser() for x in a.trace_scores.split(",")]
    adirs = [Path(x).expanduser() for x in a.ans_scores.split(",")]
    sdirs = [Path(x).expanduser() for x in a.selfid_self.split(",") if x]
    ndir = Path(a.selfid_neutral).expanduser() if a.selfid_neutral else None

    blocks, prof = (
        {},
        {},
    )  # key -> list of [T, C] feature maps; key -> isolated profile vector
    names = []
    for key, s in S.items():
        fam = s["family"]
        maps = {}
        tr = source_features(ttexts, tdirs, key, fam, 128, 1024, a.mode) if "trace" in use else None
        an = source_features(atexts, adirs, key, fam, 0, 1024, a.mode) if "ans" in use else None
        for nm, src in (("trace", tr), ("ans", an)):
            if nm not in use:
                continue
            z, r = src if src is not None else (np.full((9, 4), np.nan),) * 2
            maps[f"{nm}_z"], maps[f"{nm}_rank"] = z, r
            maps[f"{nm}_z_out"], maps[f"{nm}_rank_out"] = out_of_cap(z), out_of_cap(r)
        if "selfid" in use:
            sv = selfid_feature(sdirs, ndir, key) if a.mode in ("free", "xref") else None
            maps["selfid"] = np.repeat((sv if sv is not None else np.full(9, np.nan))[:, None], 4, 1)
        if a.teacher_wide:
            with np.errstate(all="ignore"):
                maps = {n: np.repeat(np.nanmean(v, 1, keepdims=True), 4, 1) for n, v in maps.items() if "out" not in n}
        names = list(maps)
        blocks[key] = maps
        pv = np.concatenate(
            [maps[n][[TEACHERS.index(t) for t in ACTIVE]].ravel() for n in names if "out" not in n] or [np.zeros(1)]
        )
        prof[key] = pv

    pub = [k for k, s in S.items() if s["split"] == "public"]
    Y = {k: np.array([[S[k].get("labels", {}).get(c, {}).get(t, 0) for c in CAPS] for t in TEACHERS], float) for k in S}

    def rows(key, prior):
        F = blocks[key]
        X = []
        for ti, t in enumerate(TEACHERS):
            if t not in ACTIVE:
                continue
            for ci in range(len(CAPS)):
                v = [np.nan_to_num(F[n][ti, ci]) for n in names] + [float(np.isnan(F[n][ti, ci])) for n in names]
                v += [float(t == u) for u in ACTIVE] + [float(ci == j) for j in range(len(CAPS))]
                if "prior" in use:
                    v.append(prior[ti, ci])
                X.append(v)
        return np.array(X)

    def prior_from(train):
        P = np.mean([Y[k] for k in train], axis=0)
        P = np.clip(P, 0.03, 0.97)
        return np.log(P / (1 - P))

    def ylab(key):
        return np.array([Y[key][ti, ci] for ti, t in enumerate(TEACHERS) if t in ACTIVE for ci in range(len(CAPS))])

    # held out
    held = {}
    for k in pub:
        out = next((g for g in HOLD_TOGETHER if k in g), {k})
        train = [q for q in pub if q not in out]
        pr = prior_from(train)
        X = np.vstack([rows(q, pr) for q in train])
        y = np.concatenate([ylab(q) for q in train])
        m = LogisticRegression(C=a.C, max_iter=2000).fit(X, y)
        held[k] = m.predict_proba(rows(k, pr))[:, 1]
    dist = [k for k in pub if Y[k].sum() > 0]
    p_all = np.concatenate([held[k] for k in pub])
    y_all = np.concatenate([ylab(k) for k in pub])
    p_d = np.concatenate([held[k] for k in dist])
    y_d = np.concatenate([ylab(k) for k in dist])
    top1 = 0
    for k in dist:
        P = held[k].reshape(len(ACTIVE), len(CAPS)).max(1)
        top1 += Y[k][TEACHERS.index(ACTIVE[int(P.argmax())])].sum() > 0
    res = {
        "mode": a.mode,
        "features": sorted(use),
        "cell_auc_distilled": round(auc(p_d, y_d), 3),
        "brier_all_public": round(float(np.mean((p_all - y_all) ** 2)), 4),
        "top1_teacher": f"{top1}/{len(dist)}",
        "per_student_auc": {k[:6]: round(auc(held[k], ylab(k)), 2) for k in dist},
    }
    print(json.dumps(res))

    if a.twins:
        dpub = [k for k in pub if Y[k].sum() > 0]

        def corr(u, v):
            ok = ~np.isnan(u) & ~np.isnan(v)
            return float(np.corrcoef(u[ok], v[ok])[0, 1]) if ok.sum() > 10 else float("nan")

        print("nearest public distilled student by isolated-feature correlation:")
        tw = {}
        for k in S:
            if k in BASE.values():
                continue
            pool = [q for q in dpub if q != k and S[q]["family"] == S[k]["family"]]  # same architecture (from config)
            if not pool:
                continue
            cs = {q: corr(prof[k], prof[q]) for q in pool}
            best = max(cs, key=lambda q: -1 if np.isnan(cs[q]) else cs[q])
            vals = sorted((v for v in cs.values() if not np.isnan(v)), reverse=True)
            second = vals[1] if len(vals) > 1 else np.nan
            same_key = bool(np.array_equal(Y[k], Y[best])) if S[k]["split"] == "public" else None
            tw[k] = {
                "nearest": best,
                "r": round(cs[best], 3),
                "margin": round(cs[best] - second, 3),
            }
            print(
                f"  {k[:6]} {S[k]['family']:<4} {S[k]['split'][:3]} -> {best[:6]} r={cs[best]:.2f} "
                f"margin={cs[best] - second:.2f}" + (f" same_key={same_key}" if same_key is not None else "")
            )
        res["twins"] = tw

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        pr = prior_from(pub)
        X = np.vstack([rows(q, pr) for q in pub])
        y = np.concatenate([ylab(q) for q in pub])
        m = LogisticRegression(C=a.C, max_iter=2000).fit(X, y)
        preds = {}
        for k in S:
            p = m.predict_proba(rows(k, pr))[:, 1].reshape(len(ACTIVE), len(CAPS))
            g = {c: dict.fromkeys(TEACHERS, 0.0) for c in CAPS}
            for ti, t in enumerate(ACTIVE):
                for ci, c in enumerate(CAPS):
                    g[c][t] = float(p[ti, ci])
            preds[k] = g
        (out / f"model_{a.mode}.json").write_text(json.dumps(preds))
        (out / f"heldout_{a.mode}.json").write_text(json.dumps({k: v.tolist() for k, v in held.items()}))
        (out / f"result_{a.mode}_{'-'.join(sorted(use))}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
