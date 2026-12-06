"""Combine two award forecasts for each checkpoint and audit their Brier losses."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.award_ensemble_c2.evaluate_public import CELL_PENALTY, TEACHER_PENALTY
from experiments.prompt_swap.domain_allocation import (
    active_grid,
    grid,
    matrix,
    write_new,
)


def probabilities(rows):
    rows = active_grid(rows)
    if any(
        type(p) not in (int, float) or not 0 <= p <= 1
        for domain in rows.values()
        for p in domain.values()
    ):
        raise ValueError("Expected finite probability forecasts in every cell")
    return matrix(rows)


def blend(first, second):
    midpoint = (first + second) / 2
    peaks = (first.max(axis=0) + second.max(axis=0)) / 2
    # The teacher-presence term scores the maximum across its four domains.
    midpoint[np.argmax(midpoint, axis=0), np.arange(midpoint.shape[1])] = peaks
    return midpoint


def gain_bounds(first, second, candidate):
    """Bound improvement over mean endpoint loss across all binary label grids."""
    masks = np.array(list(itertools.product((0, 1), repeat=first.shape[0])))

    def losses(values):
        cell = ((values.T[:, None, :] - masks) ** 2).sum(axis=2)
        teacher = (values.max(axis=0)[:, None] - masks.max(axis=1)) ** 2
        return CELL_PENALTY * cell + TEACHER_PENALTY * teacher

    gain = (losses(first) + losses(second)) / 2 - losses(candidate)
    return np.array([gain.min(axis=1).sum(), gain.max(axis=1).sum()])


def combine(students, first, second, held_out, audit=False):
    by_repo = {s["repo"]: s for s in students.values()}
    if set(first) != set(by_repo) or set(second) != set(by_repo):
        raise ValueError("Both endpoints must cover the complete student roster")
    result = {}
    bounds = defaultdict(list)
    for repo, row in by_repo.items():
        if row["split"] == "public" and not held_out:
            result[repo] = active_grid(second[repo])
            if result[repo] != active_grid(first[repo]):
                raise ValueError(f"Published public rows disagree for {repo}")
            continue
        p, q = probabilities(first[repo]), probabilities(second[repo])
        output = blend(p, q)
        result[repo] = grid(output)
        if audit and row["split"] == "private":
            family = row["family"]
            cohort = "gemma" if family in {"g12", "g31"} else family
            bounds[cohort].append(gain_bounds(p, q, output))
    return result, bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("students", "first", "second", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    students = json.loads(args.students.read_text())["students"]
    result, bounds = combine(
        students,
        json.loads(args.first.read_text()),
        json.loads(args.second.read_text()),
        args.held_out,
        args.audit,
    )
    write_new(args.out, result)
    if bounds:
        rows = np.concatenate(list(bounds.values()))
        cohorts = [np.mean(values, axis=0) for values in bounds.values()]
        print(
            json.dumps(
                {
                    "units": "raw points under the public loss coefficients",
                    "private_students": len(rows),
                    "smallest_individual_lower_bound": float(rows[:, 0].min()),
                    "uniform_student_gain": rows.mean(axis=0).tolist(),
                    "uniform_cohort_gain": np.mean(cohorts, axis=0).tolist(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
