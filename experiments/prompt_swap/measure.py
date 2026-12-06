"""Recover reference-free evidence from the team's frozen likelihood archives."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from domain_allocation import CAPS, TEACHERS, grid, write_new

VIEWS = ("scaled-header", "unscaled-header", "scaled-raw", "unscaled-raw")
EXCLUDED = {"reasoning-0102", "reasoning-0181", "reasoning-0182", "reasoning-0193"}
SWAP_HASH = "8b9712b8330ddfcd95cff56c4c56abd006bb9e8283b5468337d45ab7c2252a7b"
TRACE_HASH = "036de853caa25746574e53da02cf9098706879985a76afcac66866ebbc10de75"
SHORT_HASH = "0079ea8c08cdd65c571468af8c2ebf80610acc92038fffcec41863e742f7e7af"


def curves(path, allowed, max_chars=192):
    # Every point is the cumulative log probability through a character boundary.
    # A fractional token at a fixed character cutoff is linearly interpolated.
    with np.load(path, allow_pickle=False) as z:
        uids, lp, ends, off = z["uid"].tolist(), z["lp"], z["ends"], z["off"]
    if (
        len(set(uids)) != len(uids)
        or len(off) != len(uids) + 1
        or off[0] != 0
        or off[-1] != len(lp)
        or len(lp) != len(ends)
        or np.any(np.diff(off) < 0)
        or not np.isfinite(lp).all()
    ):
        raise ValueError(f"Invalid token archive {path}")
    if not set(allowed).issubset(uids):
        raise ValueError(f"Missing requested UIDs in {path}")
    out = {}
    for i, uid in enumerate(uids):
        if uid not in allowed:
            continue
        a, b = off[i : i + 2]
        e = ends[a:b]
        if len(e) and np.any(np.diff(e) < 0):
            raise ValueError(f"Nonmonotone token boundary in {uid}")
        if not len(e) or e[-1] <= 0:
            continue
        # Keep all pieces ending at the same boundary, including UTF-8 pieces.
        last = np.r_[np.diff(e) != 0, True] & (e > 0)
        out[uid] = np.interp(
            np.arange(min(max_chars, int(e[-1])) + 1),
            np.r_[0, e[last]],
            np.r_[0.0, np.cumsum(lp[a:b], dtype=float)[last]],
        )
    return out


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def unanimous(values):
    a = np.array(values)
    low, high = a.min(axis=0), a.max(axis=0)
    return np.where(low > 0, low, np.where(high < 0, high, 0.0))


def swap_evidence(path, bank):
    values = curves(path, bank)
    groups = defaultdict(dict)
    for uid, r in bank.items():
        if not uid.endswith("|correct"):
            continue
        wrong = uid.removesuffix("|correct") + "|swapped"
        if len(values[uid]) != 97 or len(values[wrong]) != 97:
            raise ValueError(f"Incomplete response {uid}")
        correct, swapped = values[uid][-1], values[wrong][-1]
        delta = correct - swapped
        groups[r["domain"], r["source"], r["prompt_id"]][TEACHERS.index(r["cand"])] = (
            delta
        )
    by_source = defaultdict(list)
    for (cap, source, _), w in groups.items():
        ranks = np.zeros(len(TEACHERS))
        for i, j in itertools.combinations(range(len(TEACHERS)), 2):
            sign = np.sign(w[i] - w[j])
            ranks[i] += sign
            ranks[j] -= sign
        by_source[cap, source].append(ranks / (len(TEACHERS) - 1))
    return center(
        np.array(
            [
                np.mean(
                    [
                        np.mean(rows, axis=0)
                        for (c, _), rows in by_source.items()
                        if c == cap
                    ],
                    axis=0,
                )
                for cap in CAPS
            ]
        )
    )


def corpus(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected the frozen text bank at {path}")
    rows = [json.loads(line) for line in data.splitlines()]
    return {r["uid"]: r for r in rows}


def trace_evidence(path, bank):
    clean = {
        u: r
        for u, r in bank.items()
        if r["cand"] in TEACHERS
        and r["prompt_id"] not in EXCLUDED
        and not r.get("tool_calls")
    }
    groups = defaultdict(dict)
    for uid, values in curves(path, clean).items():
        row = clean[uid]
        source = "bbh" if row["source"].startswith("bbh_") else row["source"]
        group = groups[
            row["domain"],
            source,
            row["prompt_id"],
            row["prompt"],
            row.get("system") or "",
        ]
        teacher = TEACHERS.index(row["cand"])
        if teacher in group:
            raise ValueError(f"Duplicate trace for {uid}")
        group[teacher] = values
    by_source = defaultdict(lambda: (np.zeros((8, 8)), np.zeros((8, 8))))
    for (cap, source, *_), group in groups.items():
        wins, counts = by_source[cap, source]
        for a, b in itertools.combinations(group, 2):
            x, y = group[a], group[b]
            end = min(len(x), len(y)) - 1
            if end < 96:
                continue
            sign = np.sign((x[end] - x[64]) - (y[end] - y[64]))
            wins[a, b] += sign
            wins[b, a] -= sign
            counts[a, b] += 1
            counts[b, a] += 1
    return center(
        np.array(
            [
                np.mean(
                    [
                        (w / (n + 1)).sum(axis=-1) / (len(TEACHERS) - 1)
                        for (c, _), (w, n) in by_source.items()
                        if c == cap
                    ],
                    axis=0,
                )
                for cap in CAPS
            ]
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "students",
        "swap-run",
        "trace-bank",
        "trace-scores",
        "raw-public",
        "raw-private",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--target", action="append", help="A target key from the supplied roster"
    )
    args = p.parse_args()
    students = json.loads(args.students.read_text())["students"]
    keys = args.target or list(students)
    if any(k not in students for k in keys) or len(keys) != len(set(keys)):
        raise ValueError("Unknown or duplicate target")
    panel = corpus(args.swap_run / "swap_panel.jsonl", SWAP_HASH)
    traces = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for k in keys:
        info = students[k]
        raw = info["weights_only"]
        if raw not in traces:
            traces[raw] = (
                corpus(args.raw_public / "short_traces.jsonl", SHORT_HASH)
                if raw
                else corpus(args.trace_bank, TRACE_HASH)
            )
        if raw:
            trace_dir = (
                args.raw_public / "results"
                if info["split"] == "public"
                else args.raw_private / k
            )
            swap = unanimous(
                [
                    swap_evidence(args.swap_run / "scores" / k / f"{v}.npz", panel)
                    for v in VIEWS
                ]
            )
            trace = unanimous(
                [trace_evidence(trace_dir / f"{v}.npz", traces[raw]) for v in VIEWS]
            )
        else:
            swap = swap_evidence(args.swap_run / "scores" / f"{k}.npz", panel)
            trace = trace_evidence(args.trace_scores / f"{k}.npz", traces[raw])
        body = {
            "repo": info["repo"],
            "reference": None,
            "swap": grid(swap),
            "trace": grid(trace),
        }
        write_new(args.out / (info["repo"].split("/")[-1] + ".json"), body)


if __name__ == "__main__":
    main()
