"""Evaluate the saved candidate and primary on the public keys."""

import hashlib
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from challenge.isolated_trace_presence.presence import HERE, primary


def panel_array(mapping, ordered):
    return np.array([[[mapping[repo][c][t] for t in primary.TEACHERS] for c in primary.CAPS] for repo in ordered])


def summarize(prob, truth, mask):
    p, y = prob[mask], truth[mask]
    paired = [
        roc_auc_score(ys.any(axis=0), ps.max(axis=0)) for ys, ps in zip(y, p, strict=True)
        if np.unique(ys.any(axis=0)).size == 2
    ]
    return {
        "targets": len(p), "cells": int(y.size), "rankable_targets": len(paired),
        "brier": float(np.mean((y - p) ** 2)), "pooled_auc": float(roc_auc_score(y.ravel(), p.ravel())),
        "mean_within_target_teacher_presence_auc": float(np.mean(paired)),
    }


def main():
    candidate_path = HERE / "public_predictions.json"
    candidate = primary.load(candidate_path)
    reference = primary.load(HERE / "public_primary.json")
    students = primary.load(HERE.parent / "students.json")["students"]
    labeled = {entry["repo"]: entry["labels"] for entry in students.values() if entry["split"] == "public"}
    ordered = sorted(labeled)
    if set(candidate) != set(reference) or set(reference) != set(labeled):
        raise ValueError("Forecasts must cover exactly the public roster")
    truth = panel_array(labeled, ordered).astype(bool)
    panels = {"primary": panel_array(reference, ordered), "trace_presence": panel_array(candidate, ordered)}
    distilled = truth.any(axis=(1, 2))
    report = {
        "sha256_forecast": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "all_public": {name: summarize(p, truth, np.ones(len(truth), bool)) for name, p in panels.items()},
        "distilled_public": {name: summarize(p, truth, distilled) for name, p in panels.items()},
        "per_student": {
            repo: {name + "_brier": float(np.mean((p[i] - truth[i]) ** 2)) for name, p in panels.items()}
            for i, repo in enumerate(ordered)
        },
    }
    for row in report["per_student"].values():
        row["delta_brier"] = row["trace_presence_brier"] - row["primary_brier"]
    (HERE / "public_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
