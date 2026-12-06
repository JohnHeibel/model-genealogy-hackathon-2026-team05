"""Fit published calibration statistics or apply them to an award-rank forecast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.award_ensemble_c2 import likelihood, opening, swap_presence
from experiments.prompt_swap.domain_allocation import (
    CAPS,
    TEACHERS,
    active_grid,
    grid,
    matrix,
    write_new,
)


def read_json(path):
    return json.loads(path.read_text())


def text_hashes(args):
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("answers", args.answer_texts),
            ("traces", args.trace_texts),
            ("swap_panel", args.swap_panel),
        )
    }


def adjusted(base, answer, trace, head, swap):
    """Update cell odds, then recalibrate each teacher's most likely domain."""
    if base.shape != (len(CAPS), len(TEACHERS)) or np.any((base < 0) | (base > 0.99)):
        raise ValueError("Expected a four-domain award grid capped at 0.99")
    if answer.shape != base.shape or trace.shape != base.shape:
        raise ValueError("Expected one answer and trace measurement per cell")
    if head.shape != (len(TEACHERS),) or swap.shape != (len(TEACHERS),):
        raise ValueError("Expected one opening and swap measurement per teacher")
    if not all(np.isfinite(a).all() for a in (base, answer, trace, head, swap)):
        raise ValueError("Nonfinite forecast or calibrated evidence")

    def log_odds(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p) - np.log1p(-p)

    def probability(x):
        return np.minimum(0.99, np.exp(-np.logaddexp(0, -x)))

    # Keep the original cap after the published z1n update.
    cell = probability(log_odds(base) + 0.5 * answer)
    cell = probability(log_odds(cell) + 0.25 * head + 0.5 * swap)
    peak = cell.max(axis=0)
    support = np.minimum(answer.mean(axis=0), trace.mean(axis=0))
    goal = probability(1.25 * log_odds(peak) + 0.5 * support)
    return np.where(cell == peak, goal, np.minimum(cell, goal))


def prompt_subset(bank, half):
    if half is None:
        return bank
    return {
        uid: row
        for uid, row in bank.items()
        if hashlib.sha256(("award-half:" + row["prompt_id"]).encode()).digest()[0] % 2
        == half
    }


def measurements(args, roster, keys, half):
    answers = prompt_subset(likelihood.c2.load_texts(args.answer_texts), half)
    traces = prompt_subset(likelihood.c2.load_texts(args.trace_texts), half)
    head_answers = prompt_subset(opening.read_answers(args.answer_texts), half)
    panel = prompt_subset(swap_presence.read_panel(args.swap_panel), half)
    result = {}
    for key in keys:
        answer_path = args.answer_scores / f"{key}.npz"
        result[key] = {
            "answer": likelihood.tail_preference(answer_path, answers),
            "trace": likelihood.tail_preference(
                args.trace_scores / f"{key}.npz", traces
            ),
            "head": opening.opening_preference(answer_path, head_answers),
            "swap": swap_presence.measure_target(
                args.swap_scores, key, panel, weights_only=roster[key]["weights_only"]
            ),
        }
    return result


def fit(args, roster):
    public = {k: row for k, row in roster.items() if row["split"] == "public"}
    raw = measurements(args, roster, public, args.probe_half)
    labels = {k: matrix(row["labels"]) for k, row in public.items()}
    families = {}
    # Unseen families (including Apertus in this roster) share the pooled fit.
    for family in [*sorted({row["family"] for row in public.values()}), "*"]:
        keys = [k for k in public if public[k]["family"] != family]
        group = {
            name: likelihood.fit_null(
                [raw[k][name] for k in keys], [labels[k] for k in keys]
            )
            for name in ("answer", "trace")
        }
        null, sd = opening.fit_opening_null(
            {k: raw[k]["head"] for k in public}, public, family
        )
        group["head"] = {"mean": null.tolist(), "scale": float(sd)}
        group["swap"] = swap_presence.fit_parameters(
            {k: raw[k]["swap"] for k in keys}, {k: public[k] for k in keys}
        )
        families[family] = group
    return {
        "version": 2,
        "text_sha256": text_hashes(args),
        "probe_half": args.probe_half,
        "teachers": list(TEACHERS),
        "domains": list(CAPS),
        "families": families,
    }


def apply(args, roster):
    calibration = read_json(args.calibration)
    if (calibration["version"], calibration["domains"], calibration["teachers"]) != (
        2,
        list(CAPS),
        list(TEACHERS),
    ):
        raise ValueError("Unexpected calibration format or teacher/domain order")
    if calibration["text_sha256"] != text_hashes(args):
        raise ValueError("Likelihood text banks differ from the frozen calibration")
    base = read_json(args.predictions)
    by_repo = {row["repo"]: key for key, row in roster.items()}
    if not base or set(base) - by_repo.keys():
        raise ValueError("Input contains an unknown target or no predictions")
    if args.held_out:
        keys = [by_repo[r] for r in base]
    else:
        if set(base) != set(by_repo):
            raise ValueError("A release must contain the complete student roster")
        keys = [by_repo[r] for r in base if roster[by_repo[r]]["split"] != "public"]
    raw = measurements(args, roster, keys, calibration["probe_half"])
    result = {r: active_grid(v) for r, v in base.items()}
    for key in keys:
        row = roster[key]
        repo = row["repo"]
        stats = calibration["families"].get(row["family"], calibration["families"]["*"])
        head = stats["head"]
        value = raw[key]
        result[repo] = grid(
            adjusted(
                matrix(base[repo]),
                likelihood.standardized(value["answer"], stats["answer"]),
                likelihood.standardized(value["trace"], stats["trace"]),
                opening.opening_z(value["head"], np.array(head["mean"]), head["scale"]),
                swap_presence.score_target(value["swap"], stats["swap"]),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("fit")
    train.add_argument(
        "--probe-half",
        type=int,
        choices=(0, 1),
        help="Refit on one disjoint question subset for a stability check.",
    )
    predict = stages.add_parser("apply")
    for p in (train, predict):
        for name in (
            "students",
            "answer-texts",
            "trace-texts",
            "answer-scores",
            "trace-scores",
            "swap-panel",
            "swap-scores",
            "out",
        ):
            p.add_argument("--" + name, type=Path, required=True)
    predict.add_argument(
        "--calibration",
        type=Path,
        default=Path(__file__).with_name("public_calibration.json"),
    )
    predict.add_argument("--predictions", type=Path, required=True)
    predict.add_argument(
        "--held-out",
        action="store_true",
        help="Every input row must be a numerical forecast.",
    )
    args = parser.parse_args()
    roster = read_json(args.students)["students"]
    write_new(
        args.out, fit(args, roster) if args.stage == "fit" else apply(args, roster)
    )


if __name__ == "__main__":
    main()
