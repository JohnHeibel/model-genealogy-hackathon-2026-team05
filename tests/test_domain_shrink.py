import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.award_ensemble_c2 import domain_shrink
from experiments.prompt_swap.domain_allocation import grid


class DomainShrinkTests(unittest.TestCase):
    def test_two_halves_preserve_peak_and_total_and_skip_ambiguous_extremes(self):
        base = np.tile([[0.1], [0.3], [0.5], [0.99]], (1, 8))
        evidence = np.zeros((2, 4, 8))
        evidence[:, 2, :] = 1.0
        evidence[1, 2, 1] = 0.99  # Only the first panel clears the threshold.
        base[0, 2] = base[1, 2]  # Tied low end.
        evidence[:, :2, 3] = np.nan  # Only one observed nonpeak.
        out = domain_shrink.adjusted(base, evidence)
        np.testing.assert_allclose(out[:, 0], [0.2, 0.3, 0.4, 0.99])
        np.testing.assert_array_equal(out[:, 1:4], base[:, 1:4])
        np.testing.assert_array_equal(out.max(axis=0), base.max(axis=0))
        np.testing.assert_allclose(out.sum(axis=0), base.sum(axis=0), atol=1e-15)

    def test_release_and_full_holdout_share_private_rows_and_protect_public_keys(self):
        students = {
            "p": {"repo": "public", "split": "public", "family": "g12"},
            "s": {"repo": "private", "split": "private", "family": "apt"},
        }
        rows = grid(np.tile([[0.1], [0.3], [0.5], [0.99]], (1, 8)))
        amounts = {c: dict(d) for c, d in rows.items()}
        amounts["reasoning"]["large"] = {"mean": 250, "variance": 0}
        stats = {"mean": np.zeros((4, 8)).tolist(), "scale": 1}
        panels = [({"a": {}}, {"*": stats}), ({"b": {}}, {"*": stats})]
        observed = np.tile([[-1.0], [0.0], [1.0], [2.0]], (1, 8))
        with patch.object(
            domain_shrink.likelihood, "tail_preference", return_value=observed
        ):
            release = domain_shrink.build(
                students, {"public": amounts, "private": rows}, Path("."), panels
            )
            held = domain_shrink.build(
                students, {"public": rows, "private": rows}, Path("."), panels, True
            )
            self.assertEqual(release["public"], amounts)
            self.assertEqual(release["private"], held["private"])
            self.assertNotEqual(release["private"], rows)
            with self.assertRaisesRegex(ValueError, "numeric"):
                domain_shrink.build(
                    students, {"public": amounts}, Path("."), panels, True
                )
