"""Add the reasoning-trace signal to reid-1's candidate file, for the private g12 students only (john-2).

Per private g12 student and capability, with the family-centred reasoning-trace scores (features.json):
  top teacher        p = max(p, TOP)        (top-1 was right in 6 of 8 public g12 cells)
  runner-up teacher  p = max(p, SECOND)     (both misses were the runner-up)
Everything else is copied unchanged: other families, teachers without traces, public answer keys.

Also a sanity check on the public g12 students, using reid-1's held-out (leave-one-student-out) predictions:
mean squared error over the 36 cells before and after the same rule. The official scorer is Brier-like but
not published, so this is a direction check, not a score.

  python build_reason_submission.py --candidate <reid-1 predictions.json> --loso <reid-1 loso_predictions.json> \
      --features features.json --students students.json --out predictions.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
TOP, SECOND = 0.65, 0.30


def bump(cells: dict, feats: dict) -> int:
    changed = 0
    for cap in CAPS:
        order = sorted(feats[cap], key=lambda t: -feats[cap][t])
        cur = cells.setdefault(cap, {})
        for t, floor in ((order[0], TOP), (order[1], SECOND)):
            old = cur.get(t, 0.0)
            if not isinstance(old, (int, float)):
                continue  # an AmountPrediction: leave it
            if old < floor:
                cur[t] = floor
                changed += 1
    return changed


def p_of(cells: dict, cap: str, t: str) -> float:
    v = cells.get(cap, {}).get(t, cells.get(t, 0.0))
    return float(v) if isinstance(v, (int, float)) else 1.0


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--candidate", required=True)
    a.add_argument("--loso", required=True)
    a.add_argument("--features", required=True)
    a.add_argument("--students", required=True)
    a.add_argument("--out", required=True)
    a.add_argument(
        "--skip-uniform",
        action="store_true",
        help="leave out students whose top teacher is the same in all 4 capabilities (the unvalidated all-ergo pattern)",
    )
    x = a.parse_args()
    cand = json.loads(Path(x.candidate).read_text())
    feats = json.loads(Path(x.features).read_text())
    S = json.loads(Path(x.students).read_text())["students"]
    repo = {e["repo"]: k for k, e in S.items()}

    # sanity check on the public g12 students
    loso = json.loads(Path(x.loso).read_text())
    loso = loso.get("predictions", loso)
    for name in list(loso):
        k = repo.get(name) or next((kk for kk in S if name.endswith(kk) or kk in name), None)
        if k is None or S[k]["family"] != "g12" or S[k]["split"] != "public" or S[k]["base"] == k:
            continue
        before = copy.deepcopy(loso[name])
        after = copy.deepcopy(loso[name])
        bump(after, feats[k])
        lab = S[k]["labels"]
        se = lambda c: sum((p_of(c, cap, t) - lab[cap][t]) ** 2 for cap in CAPS for t in TEACHERS) / 36  # noqa: E731
        print(f"public {k[:6]}: cell MSE {se(before):.4f} -> {se(after):.4f} (lower is better)")

    out = copy.deepcopy(cand)
    n_students = n_cells = 0
    for name in out:
        k = repo.get(name)
        if k is None:
            raise SystemExit(f"unknown student {name}")
        if S[k]["family"] != "g12" or S[k]["split"] != "private":
            continue
        tops = {max(feats[k][cap], key=feats[k][cap].get) for cap in CAPS}
        if x.skip_uniform and len(tops) == 1:
            print(f"  skipped {k[:6]}: top teacher {tops.pop()} in all 4 capabilities")
            continue
        n_cells += bump(out[name], feats[k])
        n_students += 1

    # validation
    assert len(out) == 43 and set(out) == set(cand), "student set changed"
    for name, cells in out.items():
        for cap, row in cells.items():
            if not isinstance(row, dict):
                continue
            for t, v in row.items():
                if isinstance(v, (int, float)):
                    assert 0.0 <= v <= 1.0 and not math.isnan(v), (name, cap, t, v)
    Path(x.out).write_text(json.dumps(out))
    print(f"changed {n_cells} cells in {n_students} private g12 students; wrote {x.out}")


if __name__ == "__main__":
    main()
