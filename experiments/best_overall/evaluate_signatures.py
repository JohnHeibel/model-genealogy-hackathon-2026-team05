"""Replay score changes against the archived public prompt-swap dry run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from teacher_signatures import matrix

# Official response to the nine numeric holdouts from apply_prompt_swap.py.
BASELINE_SHA256 = "eebe799be907b18fb84df8a5fd6162485af4af3757909d143602ee5e6cac4b78"
BASELINE_SCORES = {
    "1332faaf": 96.24682732100277,
    "378bfb1c": 66.08161666704211,
    "397bf05a": 66.05131316275128,
    "5ea7dcfd": 64.7632314049102,
    "d0f25bd6": 66.89005837591465,
    "d3b3835d": 86.66484856062954,
    "f1321ca9": 96.05329327643837,
    "fc7a68f0": 86.14781292518546,
    "fe289b95": 68.0081413701871,
}


def loss(p, y):
    cell = np.square(p - y).sum()
    teacher = np.square(p.max(axis=0) - y.max(axis=0)).sum()
    return 2.57403689041530 * cell + 17.1602459361018 * teacher


def evaluate(students, baseline, candidate):
    public = {k: s for k, s in students.items() if s["split"] == "public"}
    expected = {s["repo"] for s in public.values()}
    if set(baseline) != expected or set(candidate) != expected:
        raise ValueError("Expected exactly the nine numeric public holdouts")
    scores, distilled, strata = {}, [], {}
    for k, item in public.items():
        repo = item["repo"]
        truth = matrix(item["labels"])
        old, new = matrix(baseline[repo]), matrix(candidate[repo])
        if np.any((new < 0) | (new > 1)):
            raise ValueError(f"Invalid probability in {repo}")
        score = BASELINE_SCORES[k] + loss(old, truth) - loss(new, truth)
        # The reconstruction here covers the upper, linear segment of the scorer.
        if score < 50:
            raise ValueError("Use the official dry run for scores below 50")
        scores[k] = float(score)
        if truth.any():
            distilled.append(score)
        family = item["family"]
        stratum = "gemma" if family in {"g12", "g31"} else family
        strata.setdefault(stratum, []).append(score)
    return {
        "public_replay": float(np.mean([np.mean(v) for v in strata.values()])),
        "seven_distilled": float(np.mean(distilled)),
        "per_student": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("students", "baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = args.baseline.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASELINE_SHA256:
        raise ValueError("Expected the original branch's numeric prompt-swap holdout")
    print(
        json.dumps(
            evaluate(
                json.loads(args.students.read_text())["students"],
                json.loads(data),
                json.loads(args.candidate.read_text()),
            ),
            indent=2,
        )
    )
