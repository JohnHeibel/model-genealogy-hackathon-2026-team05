"""Score frozen forecasts on the public roster."""

from collections import Counter
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from identity import HERE, CAPABILITIES, TEACHERS, read_json


def evaluate(evidence, roster):
    rows, predictions, truth = {}, {}, {}
    for key, student in roster.items():
        if student["split"] != "public":
            continue
        result = evidence[key]
        target = np.array(
            [[student["labels"][c][t] for t in TEACHERS] for c in CAPABILITIES], bool
        )
        estimate = np.array(
            [[result["grid"][c][t] for t in TEACHERS] for c in CAPABILITIES]
        )
        actual = [t for t, present in zip(TEACHERS, target.any(axis=0)) if present]
        called = result["candidate_teachers"]
        rows[key] = {
            "status": result["status"],
            "winner": result["winner"],
            "called": called,
            "actual": actual,
            "compatible": bool(set(actual) & set(called)) if called else None,
        }
        predictions[key] = estimate
        truth[key] = target
    subsets = {
        "all_public": list(rows),
        "observed_distilled": [
            k for k, r in rows.items() if r["actual"] and r["status"] != "unobserved"
        ],
    }
    summary = {}
    for subset, keys in subsets.items():
        y, p = (
            np.stack([src[k] for k in keys]).ravel() for src in (truth, predictions)
        )
        summary[subset] = {
            "students": len(keys),
            "n_cells": len(y),
            "status": dict(Counter(rows[k]["status"] for k in keys)),
            "correct_brand_calls": sum(rows[k]["compatible"] is True for k in keys),
            "incompatible_brand_calls": sum(
                rows[k]["compatible"] is False for k in keys
            ),
            "brier": float(np.mean((p - y) ** 2)),
            "uniform_brier": float(np.mean((1 / 9 - y) ** 2)),
            "auc": float(roc_auc_score(y, p)),
        }
    return dict(summary=summary, students=rows)


if __name__ == "__main__":
    path = HERE / "public.json"
    output = evaluate(
        read_json(HERE / "evidence.json"),
        read_json(HERE.parent / "students.json")["students"],
    )
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))
