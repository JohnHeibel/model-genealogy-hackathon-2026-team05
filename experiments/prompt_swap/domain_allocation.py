"""Domain allocation on one student's four probabilities per teacher."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

CAPS = ("reasoning", "math", "IF", "agentic")
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
)


def active_grid(rows):
    if set(rows) != set(CAPS):
        raise ValueError("Expected the four challenge domains")
    for row in rows.values():
        if set(row) not in (set(TEACHERS), {*TEACHERS, "llama405"}):
            raise ValueError("Unexpected candidate teacher roster")
    return {c: {t: rows[c][t] for t in TEACHERS} for c in CAPS}


def matrix(rows):
    rows = active_grid(rows)
    values = np.array([[rows[c][t] for t in TEACHERS] for c in CAPS], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("A numerical grid contains nonfinite values")
    return values


def grid(values):
    return {
        c: dict(zip(TEACHERS, map(float, row), strict=True))
        for c, row in zip(CAPS, values, strict=True)
    }


def tilt(base, evidence, cap):
    """Shift log odds, preserving each column's sum and its probability bounds."""
    if np.any((base < 0) | (base > cap)):
        raise ValueError("Base probabilities lie outside the expected bounds")
    effect = (evidence - evidence.mean(axis=0)) * np.log(2.0)
    free = (base > 0) & (base < 1)
    p = np.where(free, base, 0.5)
    logits = np.log(p) - np.log1p(-p) + effect
    hi = np.max(abs(effect), axis=0)
    lo = -hi

    def shifted(offset):
        probs = np.exp(-np.logaddexp(0, -(logits + offset)))
        return np.where(free, np.minimum(cap, probs), base)

    total = base.sum(axis=0)
    for _ in range(54):
        mid = (lo + hi) / 2
        below = shifted(mid).sum(axis=0) < total
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    out = np.where(np.ptp(effect, axis=0) == 0, base, shifted((lo + hi) / 2))
    np.testing.assert_allclose(out.sum(axis=0), total, atol=1e-12, rtol=0)
    return out


def rank_levels(confidence, order_from):
    order = np.lexsort((confidence, np.round(order_from, 12)), axis=0)
    out = np.empty_like(confidence)
    np.put_along_axis(out, order, np.sort(confidence, axis=0), axis=0)
    return out


def load_evidence(folder, repo, reference):
    obj = json.loads((Path(folder) / (repo.split("/")[-1] + ".json")).read_text())
    if obj["repo"] != repo or obj["reference"] != reference:
        raise ValueError(f"Target or trace reference mismatch for {repo}")
    return matrix(obj["swap"]), matrix(obj["trace"])


def adjust_ranks(base, swap, trace, cap, rank_only=False):
    confidence = base if rank_only else tilt(base, trace, cap)
    return rank_levels(confidence, tilt(base, swap, 1.0))


def write_new(path, body):
    # Publish a completed file atomically; retries can reuse identical outputs.
    path = Path(path)
    data = json.dumps(body, indent=1, allow_nan=False) + "\n"
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            try:
                os.link(name, path)
            except FileExistsError:
                if path.read_text() != data:
                    raise
        finally:
            name.unlink(missing_ok=True)
