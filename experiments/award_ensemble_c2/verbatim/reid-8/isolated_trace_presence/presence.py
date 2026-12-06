"""Teacher-wide matched trace preference for one student."""

import argparse
import json
from pathlib import Path

import numpy as np

from challenge.isolated_trace_presence.rates import paired_rates
from challenge.private_forecast import predict as primary


HERE = Path(__file__).resolve().parent


def forecast(data, key, bank, profile, weights_only):
    """Only the target's own archives are selected by key."""
    if not key.isalnum():
        raise ValueError("Invalid target ID")
    baseline, _ = primary.forecast(data, key, bank, profile, weights_only)
    if weights_only:
        return baseline["primary"], dict.fromkeys(primary.TEACHERS, 0.5)
    trace = data / "scores_reason" / f"{key}.npz"
    if not trace.is_file():
        return baseline["primary"], dict.fromkeys(primary.TEACHERS, 0.5)
    rates = paired_rates(trace, bank["trace"], primary.CAPS, primary.TEACHERS, primary.KNOWN_DISCOVERY_PROMPTS)
    answer_file = data / "scores_all" / f"{key}.npz"
    answers = primary.pooled_ranks(answer_file, bank["answer"]) if answer_file.is_file() else {}
    result = {}
    for cap in primary.CAPS:
        result[cap] = {}
        for teacher in primary.TEACHERS:
            r = rates[teacher]
            factor = r / (1 - r)
            if answers and answers[cap][teacher] is not None:
                other = [answers[k][teacher] for k in primary.CAPS if k != cap and answers[k][teacher] is not None]
                centered = answers[cap][teacher] - (0.5 * np.mean(other) if other else 0.0)
                factor *= 2.0 ** (centered / 2)
            p = baseline["identity"][cap][teacher]
            result[cap][teacher] = round(float(p * factor / (1 - p + p * factor)), 6)
    return result, rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--target")
    selector.add_argument("--public", action="store_true")
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--data", type=Path, default=HERE.parent / "isolated_inputs")
    parser.add_argument("--profiles", type=Path, default=primary.HERE / "independent_70b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bank = primary.text_bank(args.data)
    if args.public:
        if args.weights_only:
            parser.error("--weights-only applies to --target")
        roster = primary.load(args.data / "students.json")["students"]
        result = {}
        for key, entry in roster.items():
            if entry["split"] == "public":
                result[entry["repo"]], _ = forecast(args.data, key, bank, args.profiles / f"{key}.json", entry["weights_only"])
    else:
        result, _ = forecast(args.data, args.target, bank, args.profiles / f"{args.target}.json", args.weights_only)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
