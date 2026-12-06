"""Apply the frozen reference-free domain adjustment after water-filled C2."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.prompt_swap.domain_allocation import (  # noqa: E402
    active_grid,
    adjust_ranks,
    grid,
    load_evidence,
    matrix,
    write_new,
)


def build(predictions, students, evidence, held_out=False, rank_only=True):
    by_repo = {v["repo"]: v["split"] for v in students.values()}
    public = {r for r, s in by_repo.items() if s == "public"}
    if set(predictions) != set(by_repo) and not (
        held_out and set(predictions) == public
    ):
        raise ValueError("The input must cover the complete roster or a public holdout")
    out = {}
    for repo, rows in predictions.items():
        rows = active_grid(rows)
        if by_repo[repo] == "public" and not held_out:
            out[repo] = rows
            continue
        swap, trace = load_evidence(evidence, repo, None)
        out[repo] = grid(adjust_ranks(matrix(rows), swap, trace, 0.99, rank_only))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "students", "evidence", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--held-out",
        action="store_true",
        help="Input public rows must be out-of-fold probabilities",
    )
    p.add_argument(
        "--mode",
        choices=("rank-only", "trace-and-swap"),
        default="rank-only",
        help="Use original confidence levels or apply the capped trace adjustment",
    )
    a = p.parse_args()
    out = build(
        json.loads(a.predictions.read_text()),
        json.loads(a.students.read_text())["students"],
        a.evidence,
        a.held_out,
        a.mode == "rank-only",
    )
    write_new(a.out, out)
