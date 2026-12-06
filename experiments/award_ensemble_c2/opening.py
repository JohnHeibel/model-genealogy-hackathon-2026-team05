"""Estimate teacher presence from the first half of each teacher answer."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from experiments.prompt_swap.domain_allocation import CAPS, TEACHERS

EXCLUDED = {"reasoning-0102", "reasoning-0181", "reasoning-0182", "reasoning-0193"}


def read_answers(path):
    """Select the active teacher answers using the prompt-swap text exclusions."""
    answers = {}
    with path.open() as lines:
        for line in lines:
            row = json.loads(line)
            if (
                row["cand"] not in TEACHERS
                or row["prompt_id"] in EXCLUDED
                or row.get("tool_calls")
            ):
                continue
            if row["uid"] in answers:
                raise ValueError(f"Duplicate answer {row['uid']}")
            answers[row["uid"]] = row
    return answers


def opening_preference(path, answers):
    """Average prompt-centered opening log likelihood over domains and prompt halves."""
    by_prompt = defaultdict(dict)
    with np.load(path, allow_pickle=False) as bank:
        uids, offsets, ends, logprobs = (
            bank[name] for name in ("uid", "off", "ends", "lp")
        )
    if (
        len(offsets) != len(uids) + 1
        or offsets[0] != 0
        or offsets[-1] != len(ends)
        or np.any(np.diff(offsets) < 0)
        or len(ends) != len(logprobs)
        or not np.isfinite(logprobs).all()
    ):
        raise ValueError(f"Invalid token likelihood archive {path}")
    if not answers.keys() <= set(uids):
        raise ValueError(f"Missing required answer likelihoods in {path}")
    for i, uid in enumerate(uids):
        answer = answers.get(str(uid))
        if answer is None:
            continue
        start, stop = offsets[i : i + 2]
        if np.any(np.diff(ends[start:stop]) < 0):
            raise ValueError(f"Nonmonotone character offsets for {uid} in {path}")
        if stop - start < 4:
            continue
        mid = start + (stop - start) // 2
        opening_chars = ends[mid - 1]
        if opening_chars <= 0 or ends[stop - 1] <= opening_chars:
            continue
        key = answer["domain"], answer["source"], answer["prompt_id"]
        rows = by_prompt[key]
        teacher = answer["cand"]
        if teacher in rows:
            raise ValueError(f"Duplicate answer for {teacher} on {key}")
        rows[teacher] = logprobs[start:mid].sum(dtype=float) / opening_chars

    groups = defaultdict(list)
    for (domain, _, prompt_id), rows in by_prompt.items():
        if len(rows) < 2:
            continue
        half = hashlib.sha256(prompt_id.encode()).digest()[0] % 2
        center = np.mean(list(rows.values()))
        for teacher, score in rows.items():
            groups[half, domain, teacher].append(score - center)

    cells = [(h, c, t) for h in (0, 1) for c in CAPS for t in TEACHERS]
    if any(cell not in groups for cell in cells):
        raise ValueError(
            f"Incomplete opening evidence by prompt half, domain or teacher in {path}"
        )
    return (
        np.array([np.mean(groups[cell]) for cell in cells])
        .reshape(2, len(CAPS), len(TEACHERS))
        .mean((0, 1))
    )


def fit_opening_null(public_preferences, roster, target_family):
    """Fit the teacher-specific null mean and pooled scale on other public families."""
    keys = [
        key
        for key, row in roster.items()
        if row["split"] == "public" and row["family"] != target_family
    ]
    if not keys:
        raise ValueError(f"No cross-family public controls for {target_family}")
    features = np.stack([public_preferences[k] for k in keys])
    if features.shape != (len(keys), len(TEACHERS)) or not np.isfinite(features).all():
        raise ValueError("Each public control needs a finite opening score per teacher")
    negatives = np.array(
        [
            [all(not roster[key]["labels"][c][t] for c in CAPS) for t in TEACHERS]
            for key in keys
        ]
    )
    if not negatives.any(0).all():
        raise ValueError(
            f"Missing cross-family absent-teacher controls for {target_family}"
        )
    null = (features * negatives).sum(0) / negatives.sum(0)
    return null, float(np.std((features - null)[negatives]))


def opening_z(preference, null_vector, pooled_sd):
    """Standardize one target's opening scores with its frozen null parameters."""
    preference = np.asarray(preference, dtype=float)
    null_vector = np.asarray(null_vector, dtype=float)
    if preference.shape != (len(TEACHERS),) or null_vector.shape != preference.shape:
        raise ValueError(
            "Opening preference and null must contain one entry per teacher"
        )
    if not np.isfinite(preference).all() or not np.isfinite(null_vector).all():
        raise ValueError("Nonfinite opening preference or null")
    if not np.isfinite(pooled_sd) or pooled_sd < 0:
        raise ValueError("Opening null scale must be finite and nonnegative")
    z = np.clip((preference - null_vector) / (pooled_sd + 1e-9), -3, 3)
    return np.clip(z / (z.std() + 1e-9), -3, 3)
