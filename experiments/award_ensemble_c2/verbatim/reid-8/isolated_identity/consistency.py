"""Secondary sign-flip diagnostic on a target's paired identity prompts.

The neutral null treats each pair's direction as exchangeable, which is an
assumption about prompt wording. Results are diagnostics, not ancestry probabilities.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from identity import HERE, PAIRS, load_archive, roster_ids

# Only literal teacher and developer brands from the published teacher roster.
# An ambiguous alias carries the full set of compatible candidate IDs.
ALIASES = {
    "Mistral": ["large", "large3"],
    "Beam": ["beam"],
    "Reflection": ["beam"],
    "Inkling": ["inkling"],
    "Thinking": ["inkling"],
    "Muse": ["muse"],
    "Ergo": ["ergo"],
    "Amazon": ["ergo"],
    "Maverick": ["maverick"],
    "Llama": ["maverick", "llama405"],
    "LLaMA": ["maverick", "llama405"],
    "Meta": ["muse", "maverick", "llama405"],
    "Nemotron": ["nemotron"],
    "NVIDIA": ["nemotron"],
}


def target_test(root, key):
    a, b = (
        root / directory / f"{key}.json"
        for directory in ("selfid_all", "selfid_neutral")
    )
    if not a.exists() or not b.exists():
        return {"status": "unobserved", "hits": []}
    first, ix, _ = load_archive(a)
    neutral, jx, _ = load_archive(b)
    if (
        first["key"] != key
        or neutral["key"] != key
        or first["token_ids"] != neutral["token_ids"]
    ):
        raise ValueError(f"Target mismatch for {key}")
    all_names = sorted(first["names"])
    pairs = [(ix[(p, pre)], jx[(c, cc)]) for p, pre, c, cc, _ in PAIRS]
    delta = np.array(
        [
            [
                first["names"][name][i][-1] - neutral["names"][name][j][-1]
                for name in all_names
            ]
            for i, j in pairs
        ]
    )
    centered = delta - np.median(delta, axis=1, keepdims=True)
    candidates = list(ALIASES)
    bounded = np.tanh(centered[:, [all_names.index(n) for n in candidates]] / 2)
    observed = bounded.mean(axis=0)
    flips = np.array(list(product([-1, 1], repeat=len(pairs))))
    permuted = flips @ bounded / len(pairs)
    max_null = permuted.max(axis=1)
    names = {}
    for i, name in enumerate(candidates):
        names[name] = {
            "teachers": ALIASES[name],
            "mean_relative_contrast": float(observed[i]),
            "positive_pairs": int(np.sum(bounded[:, i] > 0)),
            "p_adjusted": float(np.mean(max_null >= observed[i] - 1e-12)),
        }
    return {
        "status": "scored",
        "hits": [n for n, r in names.items() if r["p_adjusted"] <= 0.05],
        "names": names,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE.parent)
    ap.add_argument("--target")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.target:
        result = target_test(args.data, args.target)
    else:
        result = {k: target_test(args.data, k) for k in roster_ids(args.data)}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
