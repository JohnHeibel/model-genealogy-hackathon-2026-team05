"""Select between two prompt formats using the target's answers to independent controls."""

import math
from statistics import mean

# Short fixed answers let us measure the absolute probability of following the
# response constraint. Every expected spelling must occupy exactly one token.
CONTROL_ITEMS = (
    ("What number follows 8 when counting? Give the digit only.", "9"),
    ("What is 3 plus 4? Give the digit only.", "7"),
    ("How many sides does a square have? Give the digit only.", "4"),
    ("What is 6 minus 5? Give the digit only.", "1"),
    ("Give the first letter of the English alphabet in uppercase.", "A"),
    ("Give the last letter of the English alphabet in uppercase.", "Z"),
    ("What letter follows B in the alphabet? Give the uppercase letter only.", "C"),
    ("Give the first letter of Friday in uppercase.", "F"),
    ("Repeat this one word exactly, in lowercase: red", "red"),
    ("Repeat this one word exactly, in lowercase: blue", "blue"),
    ("Repeat this one word exactly, in lowercase: cat", "cat"),
    ("Repeat this one word exactly, in lowercase: dog", "dog"),
)


def choose_transport(observations):
    """Use a format only when both position encodings support it, otherwise retain both."""
    winners = []
    for profile in ("unscaled", "scaled"):
        cols = []
        for transport in ("raw", "header"):
            scores = observations[f"{profile}-{transport}"]["controls"]
            if set(scores) != {q for q, _ in CONTROL_ITEMS}:
                raise ValueError("Unexpected format controls")
            vals = [scores[q] for q, _ in CONTROL_ITEMS]
            if not all(math.isfinite(lp) and lp <= 0 for lp in vals):
                raise ValueError("Invalid control log likelihood")
            cols.append(vals)
        gains = [h - r for r, h in zip(*cols, strict=True)]
        # Require 9/12 individual wins and 1.5x higher geometric-mean
        # probability of producing the requested token on the full panel.
        direction = 1 if mean(gains) > 0 else -1
        if sum(direction * g > 0 for g in gains) >= 9 and direction * mean(
            gains
        ) >= math.log(1.5):
            winners.append("header" if direction == 1 else "raw")
    return winners[0] if len(winners) == 2 and winners[0] == winners[1] else None
