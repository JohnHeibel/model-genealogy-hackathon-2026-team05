"""Score teacher presence from paired trace preferences and final-layer self-identification."""

import argparse
import json
import re
from pathlib import Path

from predict import (
    ANY_TO_CELL,
    CAPS,
    HERE,
    IDENTITY_PROTOCOL,
    KNOWN_DISCOVERY_PROMPTS,
    PRIOR,
    TEACHERS,
    agreed_trace_rates,
    empty,
    identity_evidence,
    load,
    paired_rates,
    write_json,
)


def one_target(data, profiles, target, weights_only, groups, traces):
    if not re.fullmatch(r"[a-f0-9]{8}", target):
        raise ValueError("Expected an eight-character target ID")
    if weights_only:
        profile = load(profiles / f"{target}.json")
        views = profile["observations"]
        expected = {
            f"{p}-{f}" for p in ("scaled", "unscaled") for f in ("raw", "header")
        }
        if set(views) != expected:
            raise ValueError("Incomplete identity observations")
        votes = [
            identity_evidence(v["self"], v["neutral"], groups) for v in views.values()
        ]
        support = empty()
        if len({max(v, key=v.get) for v in votes}) == 1:
            support = {t: min(v[t] for v in votes) for t in TEACHERS}
        rates = agreed_trace_rates(
            profiles / f"{target}.traces.json", target, profile["report"]["snapshot"]
        )
    else:
        pair = [
            load(data / channel / f"{target}.json")
            for channel in ("selfid_all", "selfid_neutral")
        ]
        if any(record["key"] != target for record in pair):
            raise ValueError("Mismatched identity observations")
        support = identity_evidence(*pair, groups)
        rates = paired_rates(
            data / "scores_reason" / f"{target}.npz",
            traces,
            CAPS,
            TEACHERS,
            KNOWN_DISCOVERY_PROMPTS,
        )

    row = {}
    for teacher, rate in rates.items():
        start = round(PRIOR + (1 - PRIOR) * ANY_TO_CELL * support[teacher], 6)
        odds = rate / (1 - rate)
        row[teacher] = round(start * odds / (1 - start + start * odds), 6)
    return {cap: row.copy() for cap in CAPS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE.parent / "isolated_inputs")
    p.add_argument("--profiles", type=Path, default=HERE / "independent_70b")
    p.add_argument(
        "--target", help="Measure a single target without accessing the student roster"
    )
    p.add_argument("--weights-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.weights_only and not a.target:
        p.error("--weights-only selects the format for a single target")
    groups = load(IDENTITY_PROTOCOL)["groups"]
    traces = {}
    if not a.weights_only:
        with (a.data / "texts_reason.jsonl").open() as f:
            for line in f:
                item = json.loads(line)
                if item["uid"] in traces:
                    raise ValueError("Duplicate teacher trace UID")
                traces[item["uid"]] = item
    if a.target:
        result = one_target(
            a.data, a.profiles, a.target, a.weights_only, groups, traces
        )
    else:
        students = load(a.data / "students.json")["students"]
        result = {
            v["repo"]: one_target(
                a.data, a.profiles, k, v["weights_only"], groups, traces
            )
            for k, v in students.items()
        }
    write_json(a.out, result, 1)


if __name__ == "__main__":
    main()
