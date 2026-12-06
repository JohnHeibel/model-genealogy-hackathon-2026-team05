"""Combine paired full-name and position-balanced identity probes."""

import json
import math


def corroborated_names(path, target, teachers):
    raw = json.loads(path.read_text())
    if raw.get("target") != target or raw.get("protocol") != "isolated-full-names-v1":
        raise ValueError("Wrong target or identity protocol")
    if set(raw["teachers"]) != set(teachers) | {"llama405"}:
        raise ValueError("Missing or extra teacher in identity panel")
    evidence = {}
    for teacher, row in raw["teachers"].items():
        if teacher not in teachers:
            continue
        name, letter, prob = (
            row[key] for key in ("full_name_contrast", "letter_contrast", "p_presence")
        )
        if not all(map(math.isfinite, (name, letter, prob))) or not 0 <= prob <= 1:
            raise ValueError("Invalid full-name evidence")
        # The probe uses 0.1 for neutral evidence. A failure to name a teacher
        # is compatible with distillation, so only corroborated lifts count.
        evidence[teacher] = (
            max(0.0, (prob - 0.1) / 0.9) if min(name, letter) > 0 else 0.0
        )
    return evidence


def add_names(grid, evidence, any_to_cell):
    return {
        cap: {
            t: round(p + (1 - p) * any_to_cell * evidence[t], 6) for t, p in row.items()
        }
        for cap, row in grid.items()
    }
