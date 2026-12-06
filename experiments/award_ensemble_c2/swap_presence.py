"""Calibrate same-checkpoint prompt-swap ranks for teacher-wide attribution."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prompt_swap"))
from experiments.prompt_swap.domain_allocation import CAPS, TEACHERS  # noqa: E402
from experiments.prompt_swap.measure import (  # noqa: E402
    SWAP_HASH,
    corpus,
    curves,
    unanimous,
)

SHARED_PUBLIC_RECIPE = {"397bf05a", "5ea7dcfd"}


def read_panel(panel_path):
    return corpus(panel_path, SWAP_HASH)


def measure_target(scores, key, panel, *, weights_only):
    """Return matched likelihood and prompt-lift ranks by domain and teacher."""
    if weights_only:
        return None  # Raw decoder sensitivity views are outside the native calibration.
    scores_path = scores / f"{key}.npz"
    logp = curves(scores_path, panel)
    if set(logp) != set(panel) or any(len(v) != 97 for v in logp.values()):
        raise ValueError(f"Expected all 96-character answer prefixes in {scores_path}")
    by_prompt = defaultdict(dict)
    for uid, row in panel.items():
        if uid.endswith("|correct"):
            swapped = uid.removesuffix("|correct") + "|swapped"
            correct = logp[uid][-1]
            group = row["domain"], row["source"], row["prompt_id"]
            by_prompt[group][row["cand"]] = (correct, correct - logp[swapped][-1])

    by_source = defaultdict(list)
    for (domain, source, _), scores in by_prompt.items():
        values = np.array([scores[t] for t in TEACHERS])
        wins = np.sign(values[:, None, :] - values[None, :, :]).sum(axis=1)
        by_source[domain, source].append(wins / (len(TEACHERS) - 1))
    domain_ranks = [
        np.mean(
            [np.mean(rows, axis=0) for (c, _), rows in by_source.items() if c == d],
            axis=0,
        )
        for d in CAPS
    ]
    return np.stack(domain_ranks)


def fit_parameters(public_ranks, students):
    """Fit on each teacher's labeled absent domains, giving each recipe equal weight."""
    by_recipe = defaultdict(list)
    for key, rank in public_ranks.items():
        row = students[key]
        if row["split"] != "public":
            raise ValueError("Calibration accepts only public measurements")
        if row["weights_only"]:
            continue
        if rank is None:
            raise ValueError(f"Missing native prompt-swap measurements for {key}")
        absent = np.array([[not row["labels"][c][t] for t in TEACHERS] for c in CAPS])
        if rank.shape != (len(CAPS), len(TEACHERS), 2) or not np.isfinite(rank).all():
            raise ValueError(f"Invalid native prompt-swap measurements for {key}")
        # Each teacher gets one observation from this checkpoint, averaged over the
        # domains where the key excludes it. A teacher used everywhere contributes none.
        count = absent.sum(axis=0)[:, None]
        observed = np.where(absent[:, :, None], rank, 0).sum(axis=0)
        negative = np.divide(
            observed, count, out=np.full_like(observed, np.nan), where=count > 0
        )
        by_recipe["shared-oss" if key in SHARED_PUBLIC_RECIPE else key].append(negative)
    # Both members of the repeated public recipe have the same labels.
    records = [np.mean(v, axis=0) for v in by_recipe.values()]
    if not records:
        raise ValueError("No eligible public training checkpoints")
    data = np.stack(records)
    count = np.isfinite(data).sum(axis=0)
    total = np.nansum(data, axis=0)
    center = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    residual = data - center
    counts = count.sum(axis=0)
    scale = np.sqrt(
        np.divide(
            np.nansum(residual**2, axis=(0, 1)),
            counts,
            out=np.zeros_like(counts, dtype=float),
            where=counts > 0,
        )
    )
    return {
        "mean": center.tolist(),
        "scale": scale.tolist(),
        "observed": (count > 0).tolist(),
    }


def score_target(target_ranks, calibration):
    """Apply fixed training parameters to a single target; no peers needed."""
    if target_ranks is None:
        return np.zeros(len(TEACHERS))
    center = np.asarray(calibration["mean"], dtype=float)
    scale = np.asarray(calibration["scale"], dtype=float)
    observed = np.asarray(calibration["observed"], dtype=bool)
    shape = (len(TEACHERS), 2)
    target_ranks = np.asarray(target_ranks, dtype=float)
    if (
        target_ranks.shape != (len(CAPS), *shape)
        or center.shape != shape
        or observed.shape != shape
        or scale.shape != (2,)
        or not all(np.isfinite(v).all() for v in (target_ranks, center, scale))
        or np.any(scale < 0)
    ):
        raise ValueError("Invalid prompt-swap ranks or calibration parameters")
    z = np.zeros_like(center)
    np.divide(
        target_ranks.mean(axis=0) - center, scale, out=z, where=observed & (scale > 0)
    )
    return unanimous(np.clip(z, -2, 2).T)
