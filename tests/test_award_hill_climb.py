import unittest

import numpy as np

from experiments.award_ensemble_c2.hill_climb import adjusted
from experiments.award_ensemble_c2.likelihood import fit_null, standardized


class AwardHillClimbTests(unittest.TestCase):
    def test_null_uses_only_observed_negative_cells(self):
        values = np.array([[[2.0, np.nan]], [[4.0, np.nan]], [[100.0, np.nan]]])
        labels = np.array([[[0, 0]], [[0, 0]], [[1, 1]]])
        fit = fit_null(values, labels)
        np.testing.assert_array_equal(fit["mean"], [[3.0, 0.0]])
        self.assertEqual(fit["scale"], 1)
        z = standardized(values[1], fit)
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(z[0, 1], 0)

    def test_correlated_domains_retain_tied_peaks_and_cap(self):
        base = np.repeat([[0.6], [0.6], [0.1], [0.04]], 8, axis=1)
        head = np.zeros(8)
        updated = adjusted(base, np.ones_like(base), np.ones_like(base), head, head)
        self.assertTrue((updated[0] > base[0]).all())
        np.testing.assert_array_equal(updated[0], updated[1])
        opposed = adjusted(base, np.ones_like(base), -np.ones_like(base), head, head)
        self.assertTrue((opposed[0] < updated[0]).all())
        np.testing.assert_allclose(opposed[2:], updated[2:])
        cap = adjusted(base * 0 + 0.99, base * 0 + 3, base * 0 + 3, head, head)
        np.testing.assert_array_equal(cap, np.full_like(base, 0.99))

    def test_rejects_amount_or_wrong_teacher_axis(self):
        base = np.full((4, 8), 0.2)
        with self.assertRaisesRegex(ValueError, "per teacher"):
            adjusted(base, base, base, np.zeros(4), np.zeros(4))
        with self.assertRaisesRegex(ValueError, "capped"):
            adjusted(base * 100, base, base, np.zeros(8), np.zeros(8))
