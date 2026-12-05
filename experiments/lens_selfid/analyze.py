"""Compare lens_probe.py outputs: each student's name log-probs minus its base's, against the answer keys.

python experiments/lens_selfid/analyze.py --runs runs/lens-selfid --students-json challenge/students.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE_OF = {"g12": "1332faaf", "g31": "f1321ca9", "oss": "oss_base"}
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
# Names whose first token is distinctive (not a bare letter like " L" or "N") in the Gemma tokenizer.
DISTINCT = {
    "Mistral",
    "Large",
    "Beam",
    "Reflection",
    "Inkling",
    "Thinking",
    "Muse",
    "Meta",
    "Maverick",
    "Ergo",
    "Amazon",
    "Nemotron",
}
NAMES = {
    "Mistral": "large,large3",
    "Large": "large,large3",
    "Beam": "beam",
    "Reflection": "beam",
    "Inkling": "inkling",
    "Thinking": "inkling",
    "Muse": "muse",
    "Meta": "muse,maverick,llama405",
    "Llama": "maverick,llama405",
    "LLaMA": "maverick,llama405",
    "Maverick": "maverick",
    "Ergo": "ergo",
    "Amazon": "ergo",
    "Nemotron": "nemotron",
    "NVIDIA": "nemotron",
}


def load(runs: Path, key: str):
    p = runs / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else None


def summary(r) -> dict[str, tuple[float, float]]:
    """Per name: (mean over prompts of the final-layer log-prob, mean over prompts of the max over the
    middle-to-late layers, from 1/2 to the second-to-last)."""
    out = {}
    for n, rows in r["names"].items():
        a = np.array(rows)  # [prompts, layers]
        L = a.shape[1]
        out[n] = (float(a[:, -1].mean()), float(a[:, L // 2 : L - 1].max(1).mean()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--show-top", action="store_true")
    a = p.parse_args()
    runs = Path(a.runs)
    d = json.loads(Path(a.students_json).read_text())
    for key, s in d["students"].items():
        if s["split"] != "public" or s["family"] not in BASE_OF or key == BASE_OF[s["family"]]:
            continue
        r, b = load(runs, key), load(runs, BASE_OF[s["family"]])
        if r is None or b is None:
            continue
        teachers = sorted({t for c in s["labels"].values() for t, v in c.items() if v})
        sr, sb = summary(r), summary(b)
        print(f"\n== {key[:6]} ({s['family']}) true teachers: {', '.join(teachers) or 'none'}")
        print(f"{'name':<11}{'final Δ':>9}{'lens Δ':>9}   final(base)  lens(base)")
        rows = sorted(sr, key=lambda n: -(sr[n][1] - sb[n][1]))
        for n in rows:
            df, dl = sr[n][0] - sb[n][0], sr[n][1] - sb[n][1]
            print(f"{n:<11}{df:>9.2f}{dl:>9.2f}   {sr[n][0]:6.2f}({sb[n][0]:6.2f}) {sr[n][1]:6.2f}({sb[n][1]:6.2f})")
        # Per teacher: best of its distinctive names, final-layer Δ minus the median Δ of all teacher names
        # (distillation lifts every non-base name a little). Names whose first token is a bare letter are skipped.
        tnames = {n: t for n, t in NAMES.items() if t != "control"}
        med_f = np.median([sr[n][0] - sb[n][0] for n in tnames])
        med_l = np.median([sr[n][1] - sb[n][1] for n in tnames])
        line = []
        for t in TEACHERS:
            ns = [n for n, ts in tnames.items() if t in ts.split(",") and n in DISTINCT]
            f = max(sr[n][0] - sb[n][0] for n in ns) - med_f
            lz = max(sr[n][1] - sb[n][1] for n in ns) - med_l
            mark = "*" if t in teachers else " "
            line.append(f"{mark}{t}:{f:+.1f}/{lz:+.1f}")
        print("  per teacher (final/lens, vs median):", "  ".join(line))
        if a.show_top:
            for t in r["top_final"]:
                print(
                    "  ",
                    t["prefill"],
                    "| final:",
                    [w for w, _ in t["top"][:5]],
                    "| 2/3:",
                    [w for w, _ in t["top_layer_2_3"][:5]],
                )


if __name__ == "__main__":
    main()
