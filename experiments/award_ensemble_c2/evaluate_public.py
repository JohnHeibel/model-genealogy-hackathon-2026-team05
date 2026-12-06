"""Replay the nine-student public dry-run score for probability-only forecasts.

The coefficients reproduce 111 archived probability forecasts. This evaluator
uses published labels and archived public scores. It cannot verify fold
provenance, evaluate token-amount forecasts or estimate a private score.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.prompt_swap.domain_allocation import (  # noqa: E402
    CAPS,
    TEACHERS,
    matrix,
)

CELL_PENALTY = 2.57403689041530
TEACHER_PENALTY = 17.1602459361018
LOW_SCORE_SLOPE = 0.22265374003612626
COHORT = {"g12": "gemma", "g31": "gemma", "oss": "oss", "w70": "w70"}
EXPECTED_COUNTS = {"gemma": 6, "oss": 2, "w70": 1}
SCORER_ARCHIVE = ROOT / "experiments/scorer_probe/results.json"


def probabilities(row):
    """Expand omitted cells as zero and teacher-wide forecasts over all domains."""
    teachers = {*TEACHERS, "llama405"}
    if not isinstance(row, dict) or set(row) - set(CAPS) - teachers:
        raise ValueError("Unexpected public prediction fields")
    if set(row) & set(CAPS) and set(row) & teachers:
        raise ValueError("Mixed domain and teacher-wide rows are unverified")
    domains = (
        [row.get(c, {}) for c in CAPS] if set(row) & set(CAPS) else [row] * len(CAPS)
    )
    for domain in domains:
        if not isinstance(domain, dict) or set(domain) - teachers:
            raise ValueError("Unexpected teachers in public predictions")
        if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in domain.values()):
            raise ValueError(
                "Public predictions must be finite probabilities in [0, 1]"
            )
    return np.array([[domain.get(t, 0.0) for t in TEACHERS] for domain in domains])


def losses(pred, labels):
    cell = ((pred - labels) ** 2).sum(axis=(1, 2))
    teacher = ((pred.max(axis=1) - labels.max(axis=1)) ** 2).sum(axis=1)
    return CELL_PENALTY * cell + TEACHER_PENALTY * teacher


def display_score(raw):
    return np.where(raw < 50, 50 + LOW_SCORE_SLOPE * (raw - 50), raw)


def raw_score(score):
    return np.where(score < 50, 50 + (score - 50) / LOW_SCORE_SLOPE, score)


def evaluate(students, heldout, reference, archived, binary_anchor):
    public = {s["repo"]: s for s in students.values() if s["split"] == "public"}
    repos = sorted(public)
    if set(archived["public_student_scores"]) != set(repos):
        raise ValueError("Archived scores must cover precisely the public roster")
    if set(binary_anchor) != set(repos):
        raise ValueError("Only the nine archived public students are supported")
    if not set(repos).issubset(heldout) or not set(repos).issubset(reference):
        raise ValueError("Both held-out forecasts must cover all nine public students")
    families = [public[r]["family"] for r in repos]
    cohorts = [COHORT.get(f, "") for f in families]
    if {c: cohorts.count(c) for c in set(cohorts)} != EXPECTED_COUNTS:
        raise ValueError("Public architecture cohorts differ from the archived contest")
    weights = np.array([1 / (3 * EXPECTED_COUNTS[c]) for c in cohorts])
    labels = np.stack([matrix(public[r]["labels"]) for r in repos])
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Ground truth must consist of binary labels")
    anchor = np.array([binary_anchor[r] for r in repos])
    ref_loss = losses(np.stack([probabilities(reference[r]) for r in repos]), labels)
    ref_scores = np.array([archived["public_student_scores"][r] for r in repos])
    ref_raw = raw_score(ref_scores)
    if not np.allclose(anchor - ref_loss, ref_raw, rtol=0, atol=1e-7):
        raise ValueError(
            "Reference forecasts disagree with the archived student scores"
        )
    if not np.isclose(
        display_score(weights @ ref_raw), archived["public_score"], rtol=0, atol=1e-7
    ):
        raise ValueError("Reference aggregate disagrees with its student scores")
    candidate = np.stack([probabilities(heldout[r]) for r in repos])
    raw = ref_raw + ref_loss - losses(candidate, labels)
    scores = display_score(raw)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label.tobytes()].append(i)
    recipe_means = [float(scores[g].mean()) for g in groups.values()]
    distilled = np.asarray(labels.any(axis=(1, 2)))
    distilled_recipes = [
        float(scores[g].mean()) for g in groups.values() if distilled[g[0]]
    ]
    return {
        "public_score": float(display_score(weights @ raw)),
        "distilled7_mean": float(scores[distilled].mean()),
        "distilled6_without_w70_mean": float(
            scores[distilled & (np.array(cohorts) != "w70")].mean()
        ),
        "binary_recipe_macro": float(np.mean(recipe_means)),
        "distilled_binary_recipe_macro": float(np.mean(distilled_recipes)),
        "binary_recipe_count": len(recipe_means),
        "distilled_binary_recipe_count": len(distilled_recipes),
        "public_student_scores": dict(zip(repos, scores.tolist(), strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", required=True, type=Path, help="Labeled roster")
    parser.add_argument(
        "--heldout",
        required=True,
        type=Path,
        help="Candidate with held-out public rows",
    )
    parser.add_argument("--reference-heldout", required=True, type=Path)
    parser.add_argument("--reference-scores", required=True, type=Path)
    parser.add_argument(
        "--reference-name", help="Key when the archive contains several dry runs"
    )
    args = parser.parse_args()
    archive = json.loads(args.reference_scores.read_text())
    if args.reference_name:
        archive = archive[args.reference_name]
    result = evaluate(
        json.loads(args.students.read_text())["students"],
        json.loads(args.heldout.read_text()),
        json.loads(args.reference_heldout.read_text()),
        archive,
        json.loads(SCORER_ARCHIVE.read_text())["exact_binary_p1"]["per_student"],
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
