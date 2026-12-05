"""Cross-family baseline for reasoning-trace scores (john-2).

The raw (student - base) shift has the same "generic distillation" shape in every family (beam and inkling
traces rise everywhere). Family-centring removes it well in g12 (21 varied fine-tunes) but not in g31 (all
trained on large) or oss (3 of 5 are twins). Here the generic shape comes from g12 instead:

  G = mean over g12 fine-tunes of their raw [teacher, capability] shift matrices (leaving the student out)
  A  scale:      residual = R / mean(R) - G / mean(G)
  B  regression: residual = R - (a * G + b), a and b fitted by least squares over the student's 24 cells
then centred over teachers in each capability. Both variants were fixed before looking at results.

  python reason_xfam.py --students students.json --texts texts_reason.jsonl --scores ../scores --out features_xfam.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import reason_analyze as ra


def residual(R: np.ndarray, G: np.ndarray, mode: str) -> np.ndarray:
    if mode == "A":
        r = R / np.nanmean(R) - G / np.nanmean(G)
    else:
        m = ~np.isnan(R) & ~np.isnan(G)
        a, b = np.polyfit(G[m], R[m], 1)
        r = R - (a * G + b)
    return r - np.nanmean(r, 0, keepdims=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--students", required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    S = json.loads(Path(a.students).read_text())
    rt = {}
    for line in Path(a.texts).read_text().splitlines():
        t = json.loads(line)
        rt[t["uid"].removesuffix("|R")] = t
    R = {k: m for k in S["students"] if (m := ra.cell_matrix(S, rt, [Path(a.scores)], k, "|R", ra.TT)) is not None}
    fam = {k: S["students"][k]["family"] for k in R}
    fine = [k for k in R if S["students"][k].get("base") != k]
    g12 = [k for k in fine if fam[k] == "g12"]

    def G_for(k):
        return np.nanmean([R[q] for q in g12 if q != k], 0)

    out = {}
    for mode in ("A", "B"):
        print(f"== variant {mode}")
        feats = {}
        for f in ("g12", "g31", "oss"):
            sc, y, top = [], [], []
            for k in fine:
                if fam[k] != f:
                    continue
                c = residual(R[k], G_for(k), mode)
                feats[k] = c
                e = S["students"][k]
                if e["split"] != "public":
                    continue
                tops = []
                for j, cap in enumerate(ra.CAPS):
                    tr = [bool(e["labels"][cap].get(t, 0)) for t in ra.TT]
                    sc += list(c[:, j])
                    y += tr
                    if any(tr):
                        top.append(tr[int(np.nanargmax(c[:, j]))])
                    tops.append(ra.TT[int(np.nanargmax(c[:, j]))])
                print(
                    f"   {k[:6]} top per cap {tops}  true {[[t for t in ra.TT if e['labels'][cap].get(t, 0)] for cap in ra.CAPS]}"
                )
            print(f"  {f}: cell AUC {ra.auc(sc, y):.3f}  top-1 true {sum(top)}/{len(top)}")
        for k in fine:  # apt has no public check; written with the same rule
            if fam[k] == "apt":
                feats[k] = residual(R[k], G_for(k), mode)
        out[mode] = feats
    res = {
        mode: {
            k: {cap: {t: float(c[i, j]) for i, t in enumerate(ra.TT)} for j, cap in enumerate(ra.CAPS)}
            for k, c in feats.items()
        }
        for mode, feats in out.items()
    }
    Path(a.out).write_text(json.dumps(res))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
