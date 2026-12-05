"""Evaluate a previously exported forecast on the published labels of the nine public checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
DOMAINS = ("reasoning", "math", "IF", "agentic")


def metrics(truth, probability):
    rankable = []
    for ys, ps in zip(truth, probability, strict=True):
        presence = ys.any(axis=0)
        if len(np.unique(presence)) == 2:
            rankable.append(roc_auc_score(presence, ps.mean(axis=0)))
    return {
        "students": len(truth),
        "cells": int(truth.size),
        "brier": float(np.mean((truth - probability) ** 2)),
        "pooled_cell_auc": float(roc_auc_score(truth.ravel(), probability.ravel())),
        "within_target_teacher_presence_auc": float(np.mean(rankable)),
        "targets_rankable_for_teacher_presence": len(rankable),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE / "results")
    opts = parser.parse_args()
    panels = json.loads((opts.dir / "public_ablation.json").read_text())
    labels = {}
    for key_file in sorted(
        (HERE.parents[1] / "data/challenge/answer_keys").glob("*.json")
    ):
        info = json.loads(key_file.read_text())
        labels["henryac/" + key_file.stem] = info["ground_truth"]
    if len(labels) != 9:
        raise ValueError("Expected exactly nine published answer keys")
    manifest = json.loads((HERE / "live_manifest.json").read_text())
    teachers = sorted(next(iter(manifest["students"].values()))["teachers"])

    def array(panel):
        return np.array(
            [
                [[panel[k][c][t] for t in teachers] for c in DOMAINS]
                for k in sorted(labels)
            ]
        )

    y = array(labels).astype(bool)
    distilled = y.any(axis=(1, 2))
    summary = {}
    for name, panel in panels.items():
        if set(panel) != set(labels):
            raise ValueError(f"Incomplete evaluation panel {name}")
        p = array(panel).astype(float)
        summary[name] = {
            "all_public": metrics(y, p),
            "distilled_public": metrics(y[distilled], p[distilled]),
            "brier_by_student": dict(
                zip(sorted(labels), ((p - y) ** 2).mean(axis=(1, 2)), strict=True)
            ),
        }
    (opts.dir / "public_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({k: round(v["all_public"]["brier"], 6) for k, v in summary.items()})
    )


if __name__ == "__main__":
    main()
