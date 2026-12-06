"""Pool corroborated nonpeak domain levels of the calibrated award forecast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.award_ensemble_c2 import likelihood
from experiments.award_ensemble_c2.hill_climb import prompt_subset
from experiments.prompt_swap.domain_allocation import (
    CAPS,
    TEACHERS,
    active_grid,
    grid,
    matrix,
    write_new,
)


def adjusted(base, evidence):
    """Halve the gap between unique nonpeak extremes confirmed on both panels."""
    if base.shape != (len(CAPS), len(TEACHERS)) or evidence.shape != (2, *base.shape):
        raise ValueError("Expected one probability grid and two answer-evidence grids")
    if not np.isfinite(base).all() or np.any((base < 0) | (base > 0.99)):
        raise ValueError("Expected finite calibrated probabilities in [0, 0.99]")
    if np.isinf(evidence).any():
        raise ValueError("Missing likelihood evidence must use NaN")

    out = base.copy()
    for j, column in enumerate(base.T):
        observed = np.isfinite(evidence[:, :, j]).all(axis=0)
        nonpeak = np.flatnonzero((column < column.max()) & observed)
        if len(nonpeak) < 2:
            continue
        order = nonpeak[np.argsort(column[nonpeak], kind="stable")]
        low, high = order[0], order[-1]
        if column[low] == column[order[1]] or column[high] == column[order[-2]]:
            continue
        if np.all(evidence[:, high, j] - evidence[:, low, j] >= 1.0):
            step = (column[high] - column[low]) / 4
            out[low, j] += step
            out[high, j] -= step
    return out


def load_panels(answer_texts, calibration_paths):
    digest = hashlib.sha256(answer_texts.read_bytes()).hexdigest()
    bank = likelihood.c2.load_texts(answer_texts)
    panels = []
    for half, path in enumerate(calibration_paths):
        fit = json.loads(path.read_text())
        if (
            fit["version"] != 2
            or fit["probe_half"] != half
            or fit["domains"] != list(CAPS)
            or fit["teachers"] != list(TEACHERS)
            or fit["text_sha256"]["answers"] != digest
        ):
            raise ValueError(f"Incompatible panel {half} calibration or answer bank")
        nulls = {family: stats["answer"] for family, stats in fit["families"].items()}
        if "*" not in nulls:
            raise ValueError("Missing unseen-family calibration")
        for stats in nulls.values():
            mean = np.asarray(stats["mean"], dtype=float)
            scale = stats["scale"]
            if (
                mean.shape != (len(CAPS), len(TEACHERS))
                or not np.isfinite(mean).all()
                or not np.isfinite(scale)
                or scale <= 0
            ):
                raise ValueError(f"Invalid answer calibration in panel {half}")
        panels.append((prompt_subset(bank, half), nulls))
    if len(panels) != 2 or any(not bank_half for bank_half, _ in panels):
        raise ValueError("Expected two nonempty disjoint award prompt halves")
    return panels


def build(students, predictions, answer_scores, panels, held_out=False):
    public = {s["repo"] for s in students.values() if s["split"] == "public"}
    roster = {s["repo"] for s in students.values()}
    if set(predictions) != roster and not (held_out and set(predictions) == public):
        raise ValueError("Expected the full roster or the numeric nine-public holdout")

    out = {}
    for key, student in students.items():
        repo = student["repo"]
        if repo not in predictions:
            continue
        rows = active_grid(predictions[repo])
        if not held_out and repo in public:
            out[repo] = rows
            continue
        if any(
            type(p) not in (float, int) for row in rows.values() for p in row.values()
        ):
            raise ValueError(f"Expected numeric model forecasts for {repo}")
        evidence = []
        for bank_half, nulls in panels:
            raw = likelihood.tail_preference(answer_scores / f"{key}.npz", bank_half)
            stats = nulls.get(student["family"], nulls["*"])
            z = likelihood.standardized(raw, stats)
            evidence.append(np.where(np.isfinite(raw), z, np.nan))
        out[repo] = grid(adjusted(matrix(rows), np.stack(evidence)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "students",
        "predictions",
        "answer-texts",
        "answer-scores",
        "calibration-zero",
        "calibration-one",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--held-out", action="store_true", help="Use numeric forecasts")
    args = parser.parse_args()
    panels = load_panels(
        args.answer_texts, (args.calibration_zero, args.calibration_one)
    )
    out = build(
        json.loads(args.students.read_text())["students"],
        json.loads(args.predictions.read_text()),
        args.answer_scores,
        panels,
        args.held_out,
    )
    write_new(args.out, out)


if __name__ == "__main__":
    main()
