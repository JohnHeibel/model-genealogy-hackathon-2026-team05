"""Build the reference-free submission file from reffree.py outputs (john-2).

P = (1 - w_t) * model + w_t * twin_key, per cell (reid-1's transfer blend), where the twin is the nearest public
distilled student of the same architecture by the correlation of isolated features (reffree.py --twins), and
    tight: r >= 0.95                          w = 0.75
    block: otherwise, if the nearest twin beats the best public student with a different key by >= 0.05   w = 0.5
    none:  otherwise                          w = 0
w_t = w for the teacher the student's own self-ID (self minus neutral prompts) ranks first, if the twin's key has
it; w / 2 for every other teacher.
llama405 is 0 everywhere. Public students carry their answer keys (copied from a validated file).

  python build_reffree.py --students students.json --result result_free_*.json --model model_free.json \
      --public-from best-combo/predictions.json --selfid-self D1,D2 --selfid-neutral D3 --out predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reffree import CAPS, TEACHERS, selfid_feature


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--public-from", required=True)
    ap.add_argument("--selfid-self", default="")
    ap.add_argument("--selfid-neutral", default="")
    ap.add_argument("--no-twins", action="store_true", help="model only: no transfer from public students' keys")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())["students"]
    twins = json.loads(Path(a.result).read_text())["twins"]
    model = json.loads(Path(a.model).read_text())
    pubfile = json.loads(Path(a.public_from).read_text())
    sdirs = [Path(x).expanduser() for x in a.selfid_self.split(",") if x]
    ndir = Path(a.selfid_neutral).expanduser() if a.selfid_neutral else None

    def key_of(k):
        return {c: {t: int(S[k]["labels"][c][t]) for t in TEACHERS} for c in CAPS}

    repo_of = {}
    for r in pubfile:
        k = next(k for k in S if k in r or S[k]["repo"] == r)
        repo_of[k] = r
    out, report = {}, []
    for k, s in S.items():
        r = repo_of[k]
        if s["split"] == "public":
            out[r] = pubfile[r]
            continue
        P = {c: {t: (0.0 if t == "llama405" else model[k][c][t]) for t in TEACHERS} for c in CAPS}
        tw = None if a.no_twins else twins.get(k)
        w, kind = 0.0, "none"
        if tw:
            q = tw["nearest"]
            other_keys = [p for p in S if S[p]["split"] == "public" and S[p]["family"] == s["family"]]
            diff_key = [p for p in other_keys if key_of(p) != key_of(q)]
            # margin against public students with a different key (same-key neighbours are not a competing twin)
            prof_margin = tw["margin"] if diff_key else float("inf")
            if tw["r"] >= 0.95:
                w, kind = 0.75, "tight"
            elif not np.isnan(prof_margin) and prof_margin >= 0.05:
                w, kind = 0.5, "block"
        if w > 0:
            assert tw is not None  # w > 0 only when a twin was found
            sv = selfid_feature(sdirs, ndir, k)
            conf0 = TEACHERS[int(np.nanargmax(sv))] if sv is not None and not np.all(np.isnan(sv)) else None
            K = key_of(tw["nearest"])
            # the higher weight only for a self-ID pick that the twin's key confirms
            conf = conf0 if conf0 and any(K[c][conf0] for c in CAPS) else None
            for c in CAPS:
                for t in TEACHERS:
                    if t == "llama405":
                        continue
                    wt = w if t == conf else w / 2
                    P[c][t] = (1 - wt) * P[c][t] + wt * K[c][t]
            report.append(f"{k[:6]} {s['family']} -> {tw['nearest'][:6]} r={tw['r']} {kind} w={w} confirmed={conf}")
        else:
            report.append(f"{k[:6]} {s['family']} model only (r={tw['r'] if tw else None})")
        out[r] = P
    vals = [v for r, row in out.items() for c in row.values() for v in c.values() if isinstance(v, float)]
    assert len(out) == len(S) and all(0 <= v <= 1 for v in vals)
    Path(a.out).write_text(json.dumps(out))
    print("\n".join(report))
    print("wrote", a.out, len(out), "students")


if __name__ == "__main__":
    main()
