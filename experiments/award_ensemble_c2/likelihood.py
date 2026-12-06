"""Public negative calibration for answer and reasoning-trace likelihoods."""

from importlib import import_module

import numpy as np

from experiments.prompt_swap.domain_allocation import TEACHERS

# Reuse the archived span definition used to fit the previous award entries.
c2 = import_module("experiments.award_ensemble_c2.verbatim.lawrence-11.domain_c2")
ACTIVE = [c2.TEACHERS.index(t) for t in TEACHERS]


def tail_preference(path, texts):
    """Return the four domains by eight active teachers, NaN for missing text."""
    return c2.compute_c1_half2_perchar(path, texts)[ACTIVE].T


def fit_null(values, labels):
    """Use only finite, absent cells in the caller's cross-family training set."""
    x = np.stack(values)
    negative = (np.stack(labels) == 0) & np.isfinite(x)
    if not negative.any():
        raise ValueError("No public negative cells with measured likelihoods")
    counts = negative.sum(axis=0)
    total = np.where(negative, x, 0).sum(axis=0)
    mean = np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)
    scale = float((x - mean)[negative].std())
    return {"mean": mean.tolist(), "scale": scale}


def standardized(value, fit):
    """Clip against the public null, then normalize by this checkpoint's spread."""
    z = (value - np.asarray(fit["mean"])) / (fit["scale"] + 1e-9)
    z = np.clip(np.nan_to_num(z, nan=0), -3.0, 3.0)
    return np.clip(z / (z.std() + 1e-9), -3.0, 3.0)
