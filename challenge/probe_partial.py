"""Two dry runs on the public students that map partial credit: each student gets its own manipulation, so one
run gives nine readings. Appends to challenge/probes.jsonl. No submission slot is used.

  python challenge/probe_partial.py --students challenge/students.json --out challenge/probes.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe_scoring import CAPS, dry_run  # noqa: E402

T9 = [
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


def truth(e, p=1.0, neg=0.0):
    return {c: {t: (p if e["labels"][c][t] else neg) for t in T9} for c in CAPS}


def zeros():
    return {c: {t: 0.0 for t in T9} for c in CAPS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())["students"]
    E = {k: e for k, e in S.items() if e["split"] == "public"}
    R = {k: E[k]["repo"] for k in E}
    runs = {}

    A, note = {}, {}
    A[R["d3b3835d"]] = {"large": 1.0}
    note["d3b3835d"] = "large teacher-wide 1.0 (= truth presence)"
    b = zeros()
    b["reasoning"]["large"] = 1.0
    A[R["fc7a68f0"]] = b
    note["fc7a68f0"] = "large only in reasoning (1 of 4 true cells)"
    b = truth(E["d0f25bd6"])
    b["reasoning"]["beam"] = 1.0
    A[R["d0f25bd6"]] = b
    note["d0f25bd6"] = "truth + 1 false cell (beam reasoning)"
    b = truth(E["378bfb1c"])
    for c in CAPS:
        b[c]["ergo"] = 1.0
    A[R["378bfb1c"]] = b
    note["378bfb1c"] = "truth + false teacher ergo on all 4 caps"
    b = zeros()
    b["reasoning"]["beam"] = 1.0
    b["math"]["ergo"] = 1.0
    b["IF"]["large"] = 1.0
    A[R["397bf05a"]] = b
    note["397bf05a"] = "true teachers, each in a wrong capability"
    b = truth(E["5ea7dcfd"])
    b["agentic"]["large"] = 0.0
    A[R["5ea7dcfd"]] = b
    note["5ea7dcfd"] = "truth minus 1 true cell (agentic large)"
    A[R["fe289b95"]] = truth(E["fe289b95"], p=0.5)
    note["fe289b95"] = "true cells 0.5, rest 0"
    b = zeros()
    b["reasoning"]["large"] = 1.0
    A[R["1332faaf"]] = b
    note["1332faaf"] = "base: 1 false cell"
    A[R["f1321ca9"]] = {c: {t: 0.05 for t in T9} for c in CAPS}
    note["f1321ca9"] = "base: all 0.05"
    runs["partial_A"] = (A, note)

    B, note = {}, {}
    B[R["d3b3835d"]] = {"large": 0.5}
    note["d3b3835d"] = "large teacher-wide 0.5"
    B[R["fc7a68f0"]] = {"large": 0.25}
    note["fc7a68f0"] = "large teacher-wide 0.25"
    B[R["d0f25bd6"]] = {"muse": 1.0, "large": 1.0, "maverick": 1.0}
    note["d0f25bd6"] = "true teachers teacher-wide 1.0 (caps over-predicted)"
    B[R["378bfb1c"]] = {"beam": 0.5, "inkling": 0.5, "maverick": 0.5}
    note["378bfb1c"] = "true teachers teacher-wide 0.5"
    b = truth(E["397bf05a"], p=1.0, neg=0.0)
    for t in ("beam", "ergo", "large"):
        for c in CAPS:
            if not E["397bf05a"]["labels"][c][t]:
                b[c][t] = 0.1
    B[R["397bf05a"]] = b
    note["397bf05a"] = "truth + 0.1 on other caps of true teachers"
    B[R["5ea7dcfd"]] = truth(E["5ea7dcfd"], p=0.75)
    note["5ea7dcfd"] = "true cells 0.75, rest 0"
    B[R["fe289b95"]] = truth(E["fe289b95"], p=0.25)
    note["fe289b95"] = "true cells 0.25, rest 0"
    B[R["1332faaf"]] = {c: {t: 0.12 for t in T9} for c in CAPS}
    note["1332faaf"] = "base: all 0.12"
    B[R["f1321ca9"]] = {"large": 1.0}
    note["f1321ca9"] = "base: false teacher large teacher-wide"
    runs["partial_B"] = (B, note)

    with open(a.out, "a") as f:
        for name, (body, note) in runs.items():
            r = dry_run(body)
            f.write(json.dumps(dict(probe=name, ts=time.time(), notes=note, body=body, response=r)) + "\n")
            per = {k.split("/")[1][:8]: v for k, v in (r.get("public_student_scores") or {}).items()}
            print(f"== {name}: public_score={r.get('public_score')}" + ("" if per else f" {r}"))
            for k, v in per.items():
                print(f"   {k} {v:8.3f}  {note.get(k, '')}")
            time.sleep(2)


if __name__ == "__main__":
    main()
