"""Reference-free self-ID: each model against itself, no base model.

Per name: mean final-layer log-prob after the self-identity prompts minus the mean after the neutral prompts
("a popular AI model ..."), both from lens_probe.py on the same model. Per teacher: the best of its distinctive
names, minus the median over all teacher names. Evaluated on the public students; also writes
features_neutral.json {key: {teacher: score}} for every student that has both files.

python experiments/lens_selfid/analyze_neutral.py --self runs/selfid-all --neutral runs/selfid-neutral \
    --students-json challenge/students.json --out runs/selfid-neutral/features_neutral.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze import DISTINCT, NAMES, TEACHERS


def final_mean(r) -> dict[str, float]:
    return {n: float(np.array(rows)[:, -1].mean()) for n, rows in r["names"].items()}


def teacher_scores(diff: dict[str, float]) -> dict[str, float]:
    tnames = {n: t for n, t in NAMES.items() if t != "control"}
    med = float(np.median([diff[n] for n in tnames]))
    out = {}
    for t in TEACHERS:
        ns = [n for n, ts in tnames.items() if t in ts.split(",") and n in DISTINCT]
        out[t] = max(diff[n] for n in ns) - med
    return out


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self", dest="self_dir", required=True)
    p.add_argument("--neutral", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--self2", dest="self_dir2", help="second folder for self-prompt files (e.g. Apertus)")
    p.add_argument("--mode", choices=["neutral", "neutral-peer", "self-peer"], default="neutral-peer")
    p.add_argument("--out")
    a = p.parse_args()
    d = json.loads(Path(a.students_json).read_text())
    keys: dict[str, dict] = {**d["students"], **{k: {"split": "ref", **v} for k, v in d["references"].items()}}
    diffs = {}
    for key in keys:
        ps, pn = Path(a.self_dir) / f"{key}.json", Path(a.neutral) / f"{key}.json"
        if not ps.exists() and a.self_dir2:
            ps = Path(a.self_dir2) / f"{key}.json"
        if not ps.exists() or (a.mode != "self-peer" and not pn.exists()):
            continue
        fs = final_mean(json.loads(ps.read_text()))
        fn = final_mean(json.loads(pn.read_text())) if a.mode != "self-peer" else dict.fromkeys(fs, 0.0)
        diffs[key] = {n: fs[n] - fn[n] for n in fs}
    if a.mode != "neutral":
        # Same-family peer centring: subtract each name's median over the family's other students. The family's
        # base model (a student whose key is its own base) and the references are never used, so no base model.
        raw = diffs
        diffs = {}
        for key, dk in raw.items():
            fam = keys[key].get("family")
            peers = [
                k
                for k in raw
                if k != key and keys[k].get("family") == fam and keys[k].get("base") != k and keys[k]["split"] != "ref"
            ]
            if len(peers) < 2:
                continue
            diffs[key] = {n: dk[n] - float(np.median([raw[k][n] for k in peers])) for n in dk}
    feats, pos, neg, top1, n_dist = {}, [], [], 0, 0
    for key, diff in diffs.items():
        s = keys[key]
        ts = teacher_scores(diff)
        feats[key] = ts
        if s.get("split") != "public":
            continue
        true = sorted({t for c in s["labels"].values() for t, v in c.items() if v})
        best = max(ts, key=lambda t: ts[t])
        ranked = "  ".join(f"{'*' if t in true else ' '}{t}:{ts[t]:+.1f}" for t in sorted(ts, key=lambda t: -ts[t]))
        names = "  ".join(f"{n}:{diff[n]:+.1f}" for n in sorted(diff, key=lambda n: -diff[n])[:5])
        print(f"{key[:6]} {s['family']:<4} true={','.join(true) or 'none (base)'}\n   {ranked}\n   top names: {names}")
        if true:
            n_dist += 1
            top1 += best in true
            pos += [ts[t] for t in true]
            neg += [ts[t] for t in TEACHERS if t not in true]
    print(f"\npublic distilled: top-1 true teacher {top1}/{n_dist}, teacher AUC {auc(pos, neg):.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(feats, indent=1))
        print("wrote", a.out, len(feats), "models")


if __name__ == "__main__":
    main()
