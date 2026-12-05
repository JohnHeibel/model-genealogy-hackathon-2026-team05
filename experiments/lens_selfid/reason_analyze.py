"""Reasoning-trace scores (shamith-2's prefill-reason, scaled to all students by john-2): evaluate on the
public students and write per-cell features for every student.

Per student s and (teacher, capability): D_s = mean over that cell's texts of the per-token log-prob of the
teacher's reasoning trace under s, minus under s's base (Apertus has no base: raw log-prob). Then:
  centred_s = D_s - mean of D_q over the family's other fine-tunes q, then minus the mean over teachers
in each capability. Two choices of q:
  lso  every other fine-tune in the family (leave self out), as shamith-2 did with 2 students;
  lgo  only fine-tunes outside s's weight-diff group (shamith-1), so near-twins with the same recipe
       don't cancel each other's signal. Chosen as the main variant before seeing results.

  python reason_analyze.py --students students.json --texts texts_reason.jsonl --scores scores \
      [--answers ~/agents/reid-1/runs/score-public/scores,~/agents/reid-1/runs/score-private/scores] --out features.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TT = ["beam", "ergo", "inkling", "large", "muse", "nemotron"]  # teachers with reasoning traces
CAPS = ["reasoning", "math", "IF", "agentic"]
GROUPS = [  # shamith-1 weight-diff subgroups (6-hex prefixes); everyone else is a singleton
    "378bfb 9870ba",
    "038c3e a39835",
    "536a63 5ba3ff c7d392",
    "7d6c36 81ae97 9c7723",
    "d0f25b 3ebcc2 5ca812",
    "b38a45 c65c6a",
    "db5bb7 e1242b fcc75b",
    "13b7fe 7713b7 bf24be",
    "379dbc d3b383 f1a05b",
    "397bf0 5ea7dc 466465",
    "9e85d3 d13727",
    "627607 f4d6b9",
]
GROUP_OF = {k: i for i, g in enumerate(GROUPS) for k in g.split()}


def per_text(npz: Path, suffix: str) -> dict[str, float]:
    z = np.load(npz, allow_pickle=True)
    uid, lp, off = z["uid"], z["lp"], z["off"]
    return {
        str(u).removesuffix(suffix): float(lp[off[i] : off[i + 1]].mean())
        for i, u in enumerate(uid)
        if off[i + 1] > off[i]
    }


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def cell_matrix(S, texts, dirs, key, suffix, teachers) -> np.ndarray | None:
    """[teachers, caps]: mean (student - base) per-token log-prob; raw when the family has no base."""
    e = S["students"][key]
    f = next((d / f"{key}.npz" for d in dirs if (d / f"{key}.npz").exists()), None)
    if f is None:
        return None
    ps = per_text(f, suffix)
    base = e.get("base")
    pb = None
    if base and base != key:
        fb = next((d / f"{base}.npz" for d in dirs if (d / f"{base}.npz").exists()), None)
        if fb is None:
            return None
        pb = per_text(fb, suffix)
    cell = defaultdict(list)
    for u, t in texts.items():
        if t["cand"] in teachers and u in ps and (pb is None or u in pb):
            cell[(t["cand"], t["domain"])].append(ps[u] - (pb[u] if pb else 0.0))
    return np.array([[np.mean(cell[(te, c)]) if cell[(te, c)] else np.nan for c in CAPS] for te in teachers])


def centred(M: dict, S, mode: str) -> dict:
    out = {}
    for k, m in M.items():
        fam = S["students"][k]["family"]
        g = GROUP_OF.get(k[:6])
        peers = [
            q
            for q in M
            if q != k
            and S["students"][q]["family"] == fam
            and S["students"][q].get("base") != q
            and (mode == "lso" or GROUP_OF.get(q[:6]) is None or GROUP_OF.get(q[:6]) != g)
        ]
        if not peers:
            continue
        c = m - np.nanmean([M[q] for q in peers], 0)
        out[k] = c - np.nanmean(c, 0, keepdims=True)
    return out


def evaluate(C: dict, S, teachers, label: str) -> None:
    sc, y, top = [], [], []
    for k, c in C.items():
        e = S["students"][k]
        if e["split"] != "public" or e.get("base") == k or "labels" not in e:
            continue
        for j, cap in enumerate(CAPS):
            truth = [bool(e["labels"][cap].get(t, 0)) for t in teachers]
            col = c[:, j]
            if any(truth):
                top.append(truth[int(np.nanargmax(col))])
            sc += list(col)
            y += truth
    print(
        f"  {label:<28} cell AUC {auc(sc, y):.3f}  (pos {sum(y)}/{len(y)})  top-1 true in {sum(top)}/{len(top)} cells with a trace teacher"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--students", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--answers", default=None, help="comma-separated reid-1 answer score dirs, for comparison")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    S = json.loads(Path(a.students).read_text())
    rtexts = {}
    for line in Path(a.texts).read_text().splitlines():
        t = json.loads(line)
        rtexts[t["uid"].removesuffix("|R")] = t
    keys = [k for k, e in S["students"].items()]
    R = {k: m for k in keys if (m := cell_matrix(S, rtexts, [Path(a.scores)], k, "|R", TT)) is not None}
    fams = defaultdict(int)
    for k in R:
        fams[S["students"][k]["family"]] += 1
    print("reasoning scores for", len(R), "students:", dict(fams))
    print("REASONING TRACES (6 teachers)")
    for mode in ("lso", "lgo"):
        evaluate(centred(R, S, mode), S, TT, f"family-centred, {mode}")
    if a.answers:
        dirs = [Path(x).expanduser() for x in a.answers.split(",")]
        A = {k: m for k in keys if (m := cell_matrix(S, rtexts, dirs, k, "", TT)) is not None}
        print("ANSWERS, same 6 teachers and prompts (reid-1 scores)")
        for mode in ("lso", "lgo"):
            evaluate(centred(A, S, mode), S, TT, f"family-centred, {mode}")
    C = centred(R, S, "lgo")
    feats = {k: {cap: {t: float(C[k][i, j]) for i, t in enumerate(TT)} for j, cap in enumerate(CAPS)} for k in C}
    Path(a.out).write_text(json.dumps(feats))
    print("wrote", a.out, "for", len(feats), "students")


if __name__ == "__main__":
    main()
