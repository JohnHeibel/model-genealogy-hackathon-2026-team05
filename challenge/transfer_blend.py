"""Experiment 1 (reid-1): blend our held-out predictions with a copied answer key, tested on public students.

For a private student in one of john-3's weight groups, the candidate blend is
    P[c, t] = (1 - w_t) * ours[c, t] + w_t * key_anchor[c, t]
with w_t = w for the anchor teacher that the student's own self-ID corroborates (its top teacher is in the anchor's
key) and w_t = gamma * w for every other teacher (the anchor's secondary teachers, and the teachers it lacks).

Public students stand in for private ones. Each scenario gives each of the 6 distilled public students a source key:
  twin      the student's own key (what an identical twin would give; 397bf0/5ea7dc and d3b383/fc7a68 are such
            twins)
  partial   own key with the main (self-ID) teacher kept and every secondary teacher swapped for one the student
            lacks, in the same capabilities; single-teacher students get one extra false teacher in one capability
  mismatch  a key whose main teacher is not the student's (the other g12 student's, or 378bfb's)
One dry run per (scenario, gamma, w) scores all 6 at once.

  python challenge/transfer_blend.py --students challenge/students.json --held <held/variant.json> \
      --selfid challenge/selfid_all --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiments2 import grid, lab, soften  # noqa: E402
from predict import TEACHERS, selfid_scores  # noqa: E402
from probe_scoring import dry_run  # noqa: E402


def main_teacher(sid: np.ndarray | None, key: np.ndarray) -> int | None:
    """The key's teacher that self-ID corroborates: the student's top self-ID teacher, if the key has it."""
    if sid is None or not np.any(sid):
        return None
    t = int(np.argmax(sid))
    return t if key[:, t].any() else None


def blend(ours: np.ndarray, key: np.ndarray, main: int | None, w: float, gamma: float) -> np.ndarray:
    wt = np.full(len(TEACHERS), gamma * w)
    if main is not None:
        wt[main] = w
    return (1 - wt)[None, :] * ours + wt[None, :] * key


def sources(st: dict, s: str, sid: np.ndarray) -> dict[str, np.ndarray]:
    y = lab(st[s])
    main = int(np.argmax(sid))
    have = [t for t in range(len(TEACHERS)) if y[:, t].any()]
    spare = [t for t in range(len(TEACHERS)) if t not in have]
    part = y.copy()
    secondary = [t for t in have if t != main]
    if secondary:
        for t, r in zip(secondary, spare):
            part[:, r], part[:, t] = y[:, t], 0
    else:
        part[0, spare[0]] = 1
    other = "d0f25b" if s.startswith("378bfb") else "378bfb"
    other_key = next(lab(e) for k, e in st.items() if k.startswith(other))
    return {"twin": y, "partial": part, "mismatch": other_key}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--held", required=True, help="held-out raw probabilities per public student (experiments2)")
    ap.add_argument("--selfid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ws", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--gammas", default="1,0.5")
    a = ap.parse_args()
    st = json.loads(Path(a.students).read_text())["students"]
    held = {s: soften(np.array(P)) for s, P in json.loads(Path(a.held).read_text()).items()}
    sid = selfid_scores(st, Path(a.selfid))
    targets = [s for s in held if st[s].get("base") != s and s in sid and np.any(sid[s])]
    src = {s: sources(st, s, sid[s]) for s in targets}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "blend.jsonl", "a")
    for scen in ("twin", "partial", "mismatch"):
        for gamma in [float(x) for x in a.gammas.split(",")]:
            for w in [float(x) for x in a.ws.split(",")]:
                if w == 0 and (scen != "twin" or gamma != 1.0):
                    continue
                body = {}
                for s, P in held.items():
                    if s in src:
                        key = src[s][scen]
                        P = blend(P, key, main_teacher(sid[s], key), w, gamma)
                    body[st[s]["repo"]] = grid(np.clip(P, 0, 1))
                r = dry_run(body)
                per = {k.split("/")[1][:6]: x for k, x in (r.get("public_student_scores") or {}).items()}
                res: dict[str, object] = dict(
                    scenario=scen, gamma=gamma, w=w, mean=round(float(np.mean([per[s[:6]] for s in targets])), 2)
                )
                res["per"] = {s[:6]: round(per[s[:6]], 1) for s in targets}
                log.write(json.dumps(res) + "\n")
                log.flush()
                print(json.dumps(res), flush=True)
                time.sleep(1.0)


if __name__ == "__main__":
    main()
