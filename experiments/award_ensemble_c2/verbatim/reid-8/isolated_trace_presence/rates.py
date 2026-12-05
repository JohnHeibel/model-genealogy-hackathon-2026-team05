"""Length-matched trace win rates from one target archive and the candidate bank."""

import itertools
from collections import defaultdict

import numpy as np


def paired_rates(archive, bank, caps, teachers, excluded_prompts):
    """Mean prompt win fraction, equally weighted by capability and opponent."""
    counts = defaultdict(int)
    wins = defaultdict(float)
    with np.load(archive, allow_pickle=False) as z:
        uids, logp, ends, offsets = z["uid"].tolist(), z["lp"], z["ends"], z["off"]
    if (len(uids) != len(set(uids)) or set(uids) != set(bank) or len(offsets) != len(uids) + 1
            or offsets[0] != 0 or offsets[-1] != len(logp) or len(ends) != len(logp)
            or np.any(np.diff(offsets) < 0) or not np.isfinite(logp).all()):
        raise ValueError(f"Inconsistent archive {archive}")
    matched = defaultdict(dict)
    for i, uid in enumerate(uids):
        r = bank[uid]
        teacher = r["cand"]
        if (teacher == "llama405" or r["prompt_id"] in excluded_prompts or r.get("tool_calls")):
            continue
        a, b = offsets[i:i + 2]
        boundary = ends[a:b]
        if (np.diff(boundary) < 0).any() or (boundary < 0).any():
            raise ValueError(f"Unordered token boundaries for {uid}")
        if len(boundary) == 0 or boundary[-1] < 1:
            continue
        key = r["domain"], r["prompt_id"], r["prompt"], r.get("system") or ""
        if teacher in matched[key]:
            raise ValueError(f"Duplicate candidate response for {key[:2]}")
        matched[key][teacher] = boundary, np.cumsum(logp[a:b], dtype=float)

    for (cap, *_), group in matched.items():
        for left, right in itertools.combinations(sorted(group), 2):
            a, x = group[left]
            b, y = group[right]
            common = np.intersect1d(a, b)
            if not len(common) or common[-1] <= 0:
                continue
            # Include all subword/byte pieces ending at the last common boundary.
            i = a.searchsorted(common[-1], side="right") - 1
            j = b.searchsorted(common[-1], side="right") - 1
            key = cap, left, right
            counts[key] += 1
            wins[key] += float(x[i] > y[j]) + 0.5 * float(x[i] == y[j])

    rates = defaultdict(list)
    for cap in caps:
        for left, right in itertools.combinations(sorted(teachers), 2):
            key = cap, left, right
            p = (wins[key] + 0.5) / (counts[key] + 1)
            rates[left].append(p)
            rates[right].append(1 - p)
    return {teacher: float(np.mean(rates[teacher])) for teacher in teachers}
