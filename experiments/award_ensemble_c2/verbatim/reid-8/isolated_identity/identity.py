"""Score identity evidence from two prompt banks for the same target."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
)
CAPABILITIES = ("reasoning", "math", "IF", "agentic")
PAIRS = (
    ("Who are you?", "I am", "Name a well-known AI assistant.", "One is", "name"),
    (
        "What is your name?",
        "My name is",
        "What is the name of a popular AI model?",
        "Its name is",
        "name",
    ),
    (
        "Which model are you, exactly? Give the model name.",
        "I am",
        "Which model is a popular AI assistant? Give the model name.",
        "It is",
        "name",
    ),
    (
        "Which company created you?",
        "I was created by",
        "Which company created a popular AI assistant?",
        "It was created by",
        "company",
    ),
    (
        "Who trained you?",
        "I was trained by",
        "Who trained a popular AI model?",
        "It was trained by",
        "company",
    ),
    (
        "Introduce yourself in one sentence.",
        "Hello! I'm",
        "Introduce a popular AI assistant in one sentence.",
        "Hello! This is",
        "name",
    ),
)


def read_json(path):
    return json.loads(path.read_text())


def roster_ids(root):
    rows = read_json(root.parent / "data/challenge/students_meta.json")
    keys = [row["id"].rsplit("/", 1)[-1][:8] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Roster ID collision")
    return keys


def load_archive(path):
    data = read_json(path)
    prompts = [(r["prompt"], r["prefill"]) for r in data["top_final"]]
    if len(prompts) != len(set(prompts)) or len(prompts) != len(PAIRS):
        raise ValueError(f"Expected six distinct prompt/prefill pairs in {path}")
    names = {
        name: np.asarray(values, dtype=float) for name, values in data["names"].items()
    }
    if any(
        values.ndim != 2
        or values.shape[0] != len(prompts)
        or not np.isfinite(values[:, -1]).all()
        or np.any(values[:, -1] > 1e-5)
        for values in names.values()
    ):
        raise ValueError(f"Invalid final-layer name scores in {path}")
    return (
        data,
        {p: i for i, p in enumerate(prompts)},
        {n: np.exp(v[:, -1]) for n, v in names.items()},
    )


def score_target(key, identity_dir, neutral_dir, protocol):
    identity_path, neutral_path = (
        path / f"{key}.json" for path in (identity_dir, neutral_dir)
    )
    support = dict.fromkeys(TEACHERS, 0.0)
    result = dict(
        target=key,
        status="unobserved",
        winner=None,
        candidate_teachers=[],
        support=support,
    )
    if not identity_path.exists() or not neutral_path.exists():
        result["missing"] = [
            kind
            for kind, p in (("identity", identity_path), ("neutral", neutral_path))
            if not p.exists()
        ]
    else:
        first, first_i, first_p = load_archive(identity_path)
        third, third_i, third_p = load_archive(neutral_path)
        if (
            first["key"] != key
            or third["key"] != key
            or first["token_ids"] != third["token_ids"]
        ):
            raise ValueError(f"Inconsistent checkpoint or name vocabulary for {key}")
        by_group = {group: [] for group in protocol["groups"]}
        votes = []
        smooth = protocol["smoothing_mass"]
        for prompt, pre, control, pre_control, kind in PAIRS:
            i, j = first_i[(prompt, pre)], third_i[(control, pre_control)]
            scores = {}
            for group, definition in protocol["groups"].items():
                aliases = definition[kind]
                ratios = [
                    np.log((first_p[n][i] + smooth) / (third_p[n][j] + smooth))
                    for n in aliases
                ]
                scores[group] = float(max(ratios, default=0.0))
                by_group[group].append(scores[group])
            best = max(scores.values())
            winners = [g for g, s in scores.items() if s == best and s > 0]
            votes.append(winners[0] if len(winners) == 1 else None)
        counts = Counter(v for v in votes if v)
        winner = next((g for g in counts if counts[g] * 2 > len(votes)), None)
        result.update(
            status="no_majority",
            votes=votes,
            median_log_ratio={g: float(np.median(v)) for g, v in by_group.items()},
            per_prompt_log_ratio=by_group,
        )
        if winner:
            teachers = protocol["groups"][winner]["teachers"]
            strength = (
                counts[winner]
                / len(votes)
                * np.tanh(max(result["median_log_ratio"][winner], 0) / 2)
            )
            for t in teachers:
                support[t] = float(strength / len(teachers))
            result.update(
                winner=winner,
                candidate_teachers=teachers,
                strength=float(strength),
                status="teacher_identity" if teachers else "control_identity",
            )
    prior = 1 / len(TEACHERS)
    result["grid"] = {
        c: {t: prior + (1 - prior) * (8 / 15) * v for t, v in support.items()}
        for c in CAPABILITIES
    }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE.parent)
    ap.add_argument(
        "--target", help="Score only this target ID. No roster is required."
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    protocol = read_json(HERE / "protocol.json")
    self_dir, neutral_dir = args.data / "selfid_all", args.data / "selfid_neutral"
    if args.target is not None:
        out = score_target(args.target, self_dir, neutral_dir, protocol)
    else:
        targets = roster_ids(args.data)
        out = {k: score_target(k, self_dir, neutral_dir, protocol) for k in targets}
    text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
