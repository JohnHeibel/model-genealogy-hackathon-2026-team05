"""Combine frozen public-trained trace odds and within-target evidence."""
import argparse
import json
import math
import statistics
from pathlib import Path

runs = Path.home() / "agents"
here = Path(__file__).resolve().parent
base = runs / "john-2/runs/prior-nudge"
isolated = runs / "reid-8/runs/final-isolated-forecast/predictions.json"


def read(path):
    return json.loads(path.read_text())


def logit(p):
    return math.log(p / (1 - p))


def combine(grid, observations):
    result = {}
    for capability, scores in observations.items():
        odds = {t: logit(p) for t, p in scores.items()}
        center = statistics.median(odds.values())
        result[capability] = {}
        for t, value in odds.items():
            p = grid[capability][t]
            adjusted = logit(p) + 0.5 * (value - center)
            result[capability][t] = 1 / (1 + math.exp(-adjusted))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "public", "final"])
    mode = parser.parse_args().mode
    held = read(base / "heldout_none_trace_b0.5.json")
    observations = read(isolated)
    source = held.copy()
    if mode == "final":
        source = read(base / "full_none_trace_b0.5.json")
        source.update(held)
    if mode == "pilot":
        source = {s: g for s, g in held.items() if s.split("/")[-1][:6] in {"378bfb", "d0f25b"}}
    out = {s: combine(g, observations[s]) for s, g in source.items()}
    assert len(out) == {"pilot": 2, "public": 9, "final": 43}[mode]
    for g in out.values():
        assert set(g) == {"reasoning", "math", "IF", "agentic"}
        for scores in g.values():
            assert set(scores) == {"large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"}
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values())
    name = "predictions" if mode == "final" else mode
    (here / (name + ".json")).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
