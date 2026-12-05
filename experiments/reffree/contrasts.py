"""Which reference-free comparisons detect distillation? Tested against ground truth (john-2).

Signal: x[u] = mean per-token log-prob of teacher answer u (tokens 0..1024) under the student. No base model anywhere.

  C1 paired preference   per prompt, rank the teachers' answers by x (scaled -0.5..0.5), mean per (teacher, cap).
                         Cancels prompt difficulty and the student's overall fluency.
  C2 capability contrast C1[T, c] - mean of C1[T, other caps]. Cancels how predictable T's writing is in general:
                         says WHICH capability T was used for, needs no labels.
  C3 teacher presence    mean over caps of C1[T, .], minus a null for teacher T. Nulls compared:
                           none      0 (assumes every teacher's text is equally predictable)
                           panel     mean over labelled calibration students NOT trained on T (leave-one-out)
  combined               C3 (with null) + C2: a cell score.

Ground truth: john-5's 11 LoRA students of the g12 base (held-out prompts only) and the 7 distilled public students.
Calibration for the "panel" null is done three ways: within synthetic (leave one out), synthetic -> public, and
within public (leave one out; 397bf0 and 5ea7dc together).

  uv run --locked python experiments/reffree/contrasts.py --texts texts_sys.jsonl --students students.json \
      --synth ~/agents/john-5/runs/synth-students --public-scores D1,D2
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
SYNTH = {
    "S1_large": {c: ["large"] for c in CAPS},
    "S2_large3": {c: ["large3"] for c in CAPS},
    "S3_maverick": {c: ["maverick"] for c in CAPS},
    "S4_llama405": {c: ["llama405"] for c in CAPS},
    "S5_mix": {"reasoning": ["beam"], "math": ["large"], "IF": ["maverick"], "agentic": ["inkling"]},
    "S6_large_large3": {c: ["large", "large3"] for c in CAPS},
    "S7_beam": {c: ["beam"] for c in CAPS},
    "S8_inkling": {c: ["inkling"] for c in CAPS},
    "S9_muse": {c: ["muse"] for c in CAPS},
    "S10_ergo": {c: ["ergo"] for c in CAPS},
    "S11_nemotron": {c: ["nemotron"] for c in CAPS},
}
PUBLIC = ["378bfb1c", "d0f25bd6", "d3b3835d", "fc7a68f0", "397bf05a", "5ea7dcfd", "fe289b95"]


def per_text(npz: Path, skip: int = 0) -> dict[str, float]:
    z = np.load(npz, allow_pickle=True)
    uid, lp, off = z["uid"], z["lp"], z["off"]
    return {
        str(u): float(lp[off[i] + skip : min(off[i] + 1024, off[i + 1])].mean())
        for i, u in enumerate(uid)
        if off[i + 1] > off[i] + skip
    }


def pref(x: dict, texts: dict, keep) -> np.ndarray:
    """C1 [T, C]: mean per-prompt rank of each teacher's answer (higher = more likely under the student)."""
    by = defaultdict(lambda: defaultdict(list))
    for u, t in texts.items():
        if u in x and keep(t):
            by[(t["domain"], t["prompt_id"])][t["cand"]].append(x[u])
    R = defaultdict(list)
    for (c, _), d in by.items():
        if len(d) < 2:
            continue
        ts = sorted(d, key=lambda te: np.mean(d[te]))
        for r, te in enumerate(ts):
            R[(te, c)].append(r / (len(ts) - 1) - 0.5)
    return np.array([[np.mean(R[(t, c)]) if R[(t, c)] else np.nan for c in CAPS] for t in TEACHERS])


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def c2(P: np.ndarray) -> np.ndarray:
    out = np.full_like(P, np.nan)
    for j in range(len(CAPS)):
        with np.errstate(all="ignore"):
            out[:, j] = P[:, j] - np.nanmean(np.delete(P, j, axis=1), axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--students", required=True)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--public-scores", required=True)
    ap.add_argument("--no-synth", action="store_true", help="public only (e.g. traces, which synthetic lacks)")
    ap.add_argument("--skip", type=int, default=0, help="tokens to skip at the start of each text")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    texts = {}
    for line in Path(a.texts).read_text().splitlines():
        t = json.loads(line)
        texts[t["uid"]] = t
    S = json.loads(Path(a.students).read_text())["students"]
    synth = Path(a.synth).expanduser()
    train = set(json.loads((synth / "split.json").read_text()))
    pdirs = [Path(x).expanduser() for x in a.public_scores.split(",")]

    C1, Y, group = {}, {}, {}
    for k, lab in ({} if a.no_synth else SYNTH).items():
        x = per_text(synth / "scores" / f"{k}.npz")
        C1[k] = pref(x, texts, lambda t: t["prompt_id"] not in train)  # held-out prompts only
        Y[k] = np.array([[t in lab[c] for c in CAPS] for t in TEACHERS], float)
        group[k] = "synth"
    for k in PUBLIC:
        f = next(d / f"{k}.npz" for d in pdirs if (d / f"{k}.npz").exists())
        C1[k] = pref(per_text(f, a.skip), texts, lambda t: True)
        Y[k] = np.array([[S[k]["labels"][c][t] for c in CAPS] for t in TEACHERS], float)
        group[k] = "public"

    def present(k):
        return Y[k].max(1) > 0

    def null_from(cal):
        """Per-teacher null: mean teacher-wide C1 over calibration students not trained on that teacher."""
        out = np.zeros(len(TEACHERS))
        for i in range(len(TEACHERS)):
            v = [np.nanmean(C1[q][i]) for q in cal if not present(q)[i]]
            out[i] = np.mean(v) if v else 0.0
        return out

    def loo(k, pool):
        tog = {"397bf05a", "5ea7dcfd"}
        return [q for q in pool if q != k and not (k in tog and q in tog)]

    syn = [k for k in C1 if group[k] == "synth"]
    pub = [k for k in C1 if group[k] == "public"]
    rows = []
    for name, students, calib in (
        ("synthetic, null from other synthetic", syn, lambda k: loo(k, syn)),
        ("public, null none", pub, None),
        ("public, null from synthetic panel", pub, lambda k: syn),
        ("public, null from other public", pub, lambda k: loo(k, pub)),
        ("public, null from synthetic + other public", pub, lambda k: syn + loo(k, pub)),
    ):
        tw_s, tw_y, cell_s, cell_y, c2_s, c2_y, top = [], [], [], [], [], [], 0
        for k in students:
            P = C1[k]
            nul = null_from(calib(k)) if calib else np.zeros(len(TEACHERS))
            tw = np.nanmean(P, 1) - nul
            tw_s += list(tw)
            tw_y += list(present(k))
            top += bool(present(k)[int(np.nanargmax(tw))])
            D = c2(P)
            cell = tw[:, None] + D
            cell_s += list(cell.ravel())
            cell_y += list(Y[k].ravel())
            # capability localisation: only teachers present in some but not all capabilities
            for i in range(len(TEACHERS)):
                if 0 < Y[k][i].sum() < len(CAPS):
                    c2_s += list(D[i])
                    c2_y += list(Y[k][i])
        rows.append(
            {
                "test": name,
                "teacher_presence_auc (C3)": round(auc(tw_s, tw_y), 3),
                "top_teacher_right": f"{top}/{len(students)}",
                "capability_auc (C2, partial teachers)": round(auc(c2_s, c2_y), 3) if c2_y else None,
                "n_partial_cells": len(c2_y),
                "cell_auc (C3+C2)": round(auc(cell_s, cell_y), 3),
            }
        )
    raw_cell: dict[str, float | list] = {g: [] for g in ("synth", "public")}
    for g, ks in (("synth", syn), ("public", pub)):
        if not ks:
            continue
        s = np.concatenate([C1[k].ravel() for k in ks])
        y = np.concatenate([Y[k].ravel() for k in ks])
        raw_cell[g] = round(auc(s, y), 3)
    for r in rows:
        print(json.dumps(r))
    print(json.dumps({"C1 raw cell AUC (no null)": raw_cell}))
    print("per-student teacher-wide C1 minus synthetic-panel null (* = true teacher):")
    nul_syn = null_from(syn)
    for k in syn + pub:
        nul = null_from(loo(k, syn)) if k in syn else nul_syn
        tw = np.nanmean(C1[k], 1) - nul
        order = np.argsort(-tw)
        print(
            f"  {k[:15]:<16}"
            + " ".join(f"{'*' if present(k)[i] else ' '}{TEACHERS[i]}:{tw[i]:+.2f}" for i in order[:5])
        )
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": rows, "raw_cell": raw_cell}, indent=1))


if __name__ == "__main__":
    main()
