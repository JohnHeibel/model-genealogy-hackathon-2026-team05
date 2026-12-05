"""Score jlens.py outputs against the public answer keys.

#1 self-ID: per teacher, the best of its distinctive names; J-lens z averaged over the 6 prompts and layers
   [L/2, 5L/6); student minus base, minus the median over teachers. Compared with the final-layer log-prob.
#2 per capability: per (teacher, capability), the mean over that capability's prompts, the layer band and the
   teacher's habit tokens; student minus base, minus the median over the 9 teachers in that capability.
   AUC over all (student, teacher, capability) cells of the distilled public students, J-lens vs final layer.

  python experiments/lens_selfid/jlens_analyze.py --runs <dir> --students-json challenge/students.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE_OF = {"g12": "1332faaf", "g31": "f1321ca9", "oss": "oss_base"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
# One main name per teacher (aliases like "Thinking" or "Meta" also fire for the bases).
NAME_OF = {
    "large": ["Mistral"],
    "large3": ["Mistral"],
    "beam": ["Beam"],
    "inkling": ["Inkling"],
    "muse": ["Muse"],
    "ergo": ["Ergo"],
    "maverick": ["Maverick"],
    "llama405": ["Meta"],
    "nemotron": ["Nemotron"],
}


def auc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = s.argsort().argsort() + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def load(runs: Path, key: str):
    p = runs / f"{key}.npz"
    return (dict(np.load(p)), json.loads((runs / f"{key}.json").read_text())) if p.exists() else None


BAND = "mid"


def band(L: int) -> slice:
    """mid = [L/2, 5L/6), chosen before any result; late = [2L/3, L), chosen after the 378bfb smoke test."""
    return slice(L // 2, (5 * L) // 6) if BAND == "mid" else slice((2 * L) // 3, L)


def selfid(r, m) -> tuple[dict, dict]:
    """per teacher: (J-lens score, final-layer log-prob score), before base subtraction."""
    zl = r["selfid_z"][:, band(m["layers"])].mean((0, 1))  # [N]
    fl = r["selfid_final_lp"].mean(0)
    j = {t: max(zl[m["names"][n]].max() for n in NAME_OF[t]) for t in TEACHERS}
    f = {t: max(fl[m["names"][n]].max() for n in NAME_OF[t]) for t in TEACHERS}
    return j, f


def capability(r, m) -> tuple[np.ndarray, np.ndarray]:
    """[4 caps, 9 teachers]: mean habit-token z (J-lens band) and mean final-layer log-prob."""
    zc = r["cap_z"][:, :, band(m["layers"])].mean((1, 2))  # [4, N]
    fc = r["cap_final_lp"].mean(1)  # [4, N]
    J = np.array([[zc[c, m["habits"][f"{t}|{CAPS[c]}"]].mean() for t in TEACHERS] for c in range(4)])
    F = np.array([[fc[c, m["habits"][f"{t}|{CAPS[c]}"]].mean() for t in TEACHERS] for c in range(4)])
    return J, F


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--band", default="mid", choices=["mid", "late"])
    a = p.parse_args()
    global BAND
    BAND = a.band
    print("layer band:", BAND)
    runs = Path(a.runs)
    d = json.loads(Path(a.students_json).read_text())
    cells = {"J": [], "F": [], "y": []}
    tl = {"J": [], "F": [], "y": []}
    for key, s in d["students"].items():
        if s["split"] != "public" or s["family"] not in BASE_OF or key == BASE_OF[s["family"]]:
            continue
        r, b = load(runs, key), load(runs, BASE_OF[s["family"]])
        if r is None or b is None:
            continue
        lab = s["labels"]
        true_t = [t for t in TEACHERS if any(lab[c][t] for c in CAPS)]
        print(f"\n== {key[:6]} ({s['family']}) teachers: {', '.join(true_t)}")

        js, fs = selfid(*r)
        jb, fb = selfid(*b)
        dj = {t: js[t] - jb[t] for t in TEACHERS}
        df = {t: fs[t] - fb[t] for t in TEACHERS}
        mj, mf = np.median(list(dj.values())), np.median(list(df.values()))
        print(
            "  #1 self-ID  (J-lens / final, vs median):",
            "  ".join(f"{'*' if t in true_t else ' '}{t}:{dj[t] - mj:+.2f}/{df[t] - mf:+.1f}" for t in TEACHERS),
        )
        for t in TEACHERS:
            tl["J"].append(dj[t] - mj)
            tl["F"].append(df[t] - mf)
            tl["y"].append(t in true_t)

        Js, Fs = capability(*r)
        Jb, Fb = capability(*b)
        DJ, DF = Js - Jb, Fs - Fb
        DJ -= np.median(DJ, 1, keepdims=True)
        DF -= np.median(DF, 1, keepdims=True)
        for ci, c in enumerate(CAPS):
            pos = [t for t in TEACHERS if lab[c][t]]
            top = sorted(TEACHERS, key=lambda t: -DJ[ci, TEACHERS.index(t)])[:3]
            topf = sorted(TEACHERS, key=lambda t: -DF[ci, TEACHERS.index(t)])[:3]
            print(f"  #2 {c:<9} true {pos or '-'}  J-lens top {top}  final top {topf}")
            for ti, t in enumerate(TEACHERS):
                cells["J"].append(DJ[ci, ti])
                cells["F"].append(DF[ci, ti])
                cells["y"].append(bool(lab[c][t]))
    if tl["y"]:
        print(
            f"\n#1 teacher-level AUC: J-lens {auc(tl['J'], tl['y']):.2f}   final layer {auc(tl['F'], tl['y']):.2f}"
            f"   ({sum(tl['y'])} positives of {len(tl['y'])})"
        )
    if cells["y"]:
        print(
            f"#2 cell-level AUC:    J-lens {auc(cells['J'], cells['y']):.2f}   final layer {auc(cells['F'], cells['y']):.2f}"
            f"   ({sum(cells['y'])} positives of {len(cells['y'])})"
        )


if __name__ == "__main__":
    main()
