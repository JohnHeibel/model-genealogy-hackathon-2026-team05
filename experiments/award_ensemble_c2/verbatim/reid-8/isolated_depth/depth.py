"""Assess identity contrasts strictly before the final layer of one target."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
QUERY_BANK = HERE.parent / "isolated_loader/identity_queries.json"
GROUP_BANK = HERE.parent / "isolated_identity/protocol.json"
TEACHERS = ("large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron")
KINDS = ("name", "name", "name", "company", "company", "name")


def read(path):
    return json.loads(path.read_text())


def group_shares(bank, expected_queries, groups, depth_slice):
    queries = [[row["prompt"], row["prefill"]] for row in bank["top_final"]]
    if queries != expected_queries:
        raise ValueError("Unexpected query order or prefill")
    arrays = {}
    names = {alias for group in groups.values() for kind in set(KINDS) for alias in group[kind]}
    for name in names:
        arr = np.asarray(bank["names"][name], dtype=float)
        if arr.shape != (len(KINDS), bank["layers"]):
            raise ValueError(f"Invalid layer count for {name}")
        intermediates = arr[:, depth_slice]
        if not np.isfinite(intermediates).all() or np.any(intermediates > 1e-5):
            raise ValueError(f"Invalid intermediate log probability for {name}")
        arrays[name] = intermediates
    scores = []
    for i, kind in enumerate(KINDS):
        depth_count = depth_slice.stop - depth_slice.start
        logits = np.full((len(groups), depth_count), -np.inf)
        for j, group in enumerate(groups.values()):
            if group[kind]:
                logits[j] = np.maximum.reduce([arrays[name][i] for name in group[kind]])
        mass = np.exp(logits - logits.max(axis=0))
        scores.append(mass / mass.sum(axis=0))
    return np.stack(scores)


def depth_evidence(data, target, *, weights_only=False):
    if not target.isalnum():
        raise ValueError("Expected an alphanumeric target ID")
    zero = dict.fromkeys(TEACHERS, 0.0)
    if weights_only:
        return zero, "weights-only: no independent depth measurement"
    paths = [data / directory / f"{target}.json" for directory in ("selfid_all", "selfid_neutral")]
    if not all(path.is_file() for path in paths):
        return zero, "missing paired depth measurement"
    first, third = (read(path) for path in paths)
    if first["key"] != target or third["key"] != target or first["token_ids"] != third["token_ids"]:
        raise ValueError("Inconsistent target or candidate vocabulary")
    layers = first["layers"]
    if layers != third["layers"] or not isinstance(layers, int) or layers < 1:
        raise ValueError("Inconsistent layer counts")
    start, stop = 2 * layers // 3, layers - 1
    if start >= stop:
        return zero, "no measured intermediate layer in the final third"
    groups, queries = read(GROUP_BANK)["groups"], read(QUERY_BANK)
    window = slice(start, stop)
    delta = group_shares(first, queries["self"], groups, window) - group_shares(third, queries["neutral"], groups, window)
    persistent = np.median(delta, axis=2)
    kinds = np.asarray(KINDS)
    evidence = (np.median(persistent[kinds == "name"], axis=0) + np.median(persistent[kinds == "company"], axis=0)) / 2
    for value, group in zip(evidence, groups.values(), strict=True):
        for teacher in group["teachers"]:
            zero[teacher] += float(value) / len(group["teachers"])
    return {t: float(np.clip(v, -1, 1)) for t, v in zero.items()}, f"measured layers {start + 1} through {stop} of {layers}"


def apply(grid, evidence):
    amended = {}
    for cap, row in grid.items():
        amended[cap] = {}
        for teacher, p in row.items():
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Invalid baseline probability")
            factor = 2.0 ** evidence[teacher]
            amended[cap][teacher] = p * factor / (1 - p + p * factor)
    return amended


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data", type=Path, default=HERE.parent / "isolated_inputs")
    parser.add_argument("--weights-only", action="store_true", help="Abstain for a target lacking independently decoded depth measurements")
    args = parser.parse_args()
    evidence, status = depth_evidence(args.data, args.target, weights_only=args.weights_only)
    print(json.dumps({"target": args.target, "status": status, "evidence": evidence}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
