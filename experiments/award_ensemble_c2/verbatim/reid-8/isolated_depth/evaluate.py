"""Evaluate the frozen depth rule against cached primary grids and local public keys."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from depth import HERE, GROUP_BANK, QUERY_BANK, TEACHERS, apply, depth_evidence, read


CAPS = ("reasoning", "math", "IF", "agentic")
CHALLENGE = HERE.parent
FROZEN = {
    HERE / "depth.py": "17ad01c1f93c7031d4875309f2588bbb64a7ca44cdc94a3f51b7db776d7616a3",
    HERE / "PROTOCOL.md": "4d826158e578637b726e0309837a0e79640e30785fe9150e6ed70f1e4a59e068",
    GROUP_BANK: "43e14546b64c41ae9a39e39a406bf65f238264e6c5e4825ee8c4434ad722473a",
    QUERY_BANK: "357aafb5ea9700d301d69fa3cfb018e7bd5bd475ae99b443ab75376c71a6cc7b",
}


def array(grid):
    return np.array([[grid[c][t] for t in TEACHERS] for c in CAPS])


def evaluate():
    for path, expected in FROZEN.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input or protocol changed: {path}")
    data = CHALLENGE / "isolated_inputs"
    primary = read(HERE / "frozen_public_ablation.json")["primary"]
    roster = {k: v for k, v in read(data / "students.json")["students"].items() if v["split"] == "public"}
    if set(primary) != {r["repo"] for r in roster.values()}:
        raise ValueError("Public rosters differ")
    uniform = {c: dict.fromkeys(TEACHERS, 1 / len(TEACHERS)) for c in CAPS}
    names = ("uniform", "primary", "depth_only", "primary_plus_depth")
    scores = {name: [] for name in names}
    labels, students = [], {}
    for target, info in roster.items():
        repo = info["repo"]
        effects, status = depth_evidence(data, target, weights_only=info["weights_only"])
        y = array(read(CHALLENGE.parent / "data/challenge/answer_keys" / (repo.split("/")[-1] + ".json"))["ground_truth"])
        labels.append(y)
        any_labels = np.any(y, axis=0)
        results = {}
        for name, grid in zip(names, (uniform, primary[repo], apply(uniform, effects), apply(primary[repo], effects)), strict=True):
            p = array(grid)
            scores[name].append(p)
            results[name] = {
                "brier": float(np.mean((y-p)**2)),
                "any_teacher_auc": float(roc_auc_score(any_labels, p.mean(axis=0))) if any_labels.min() != any_labels.max() else None,
            }
        students[target] = {"status": status, "evidence": effects, "metrics": results}
    summary = {}
    for name, predictions in scores.items():
        valid = [r["metrics"][name]["any_teacher_auc"] for r in students.values() if r["metrics"][name]["any_teacher_auc"] is not None]
        y, p = np.ravel(labels), np.ravel(predictions)
        summary[name] = {
            "cells": len(y), "students": len(labels), "brier": float(np.mean((y-p)**2)),
            "pooled_auc": float(roc_auc_score(y, p)), "any_teacher_auc_students": len(valid),
            "macro_within_student_any_teacher_auc": float(np.mean(valid)),
        }
    return {"summary": summary, "students": students}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "public.json")
    args = parser.parse_args()
    result = evaluate()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))
