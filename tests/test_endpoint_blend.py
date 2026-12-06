import itertools
import unittest

import numpy as np

from experiments.award_ensemble_c2.endpoint_blend import blend, gain_bounds
from experiments.award_ensemble_c2.evaluate_public import CELL_PENALTY, TEACHER_PENALTY


class EndpointBlendTests(unittest.TestCase):
    def test_peaks_average_even_when_endpoints_disagree_on_the_best_domain(self):
        p = np.array([[0.9, 0.1], [0.1, 0.7]])
        q = np.array([[0.2, 0.2], [0.6, 0.4]])
        result = blend(p, q)
        np.testing.assert_allclose(result, [[0.75, 0.15], [0.35, 0.55]])
        np.testing.assert_array_equal(result, blend(q, p))

        # Joint brute force also checks that per-teacher bounds add correctly.
        gains = []
        for bits in itertools.product((0, 1), repeat=p.size):
            y = np.array(bits).reshape(p.shape)

            def loss(x):
                cell = np.sum((x - y) ** 2)
                teacher = np.sum((x.max(axis=0) - y.max(axis=0)) ** 2)
                return CELL_PENALTY * cell + TEACHER_PENALTY * teacher

            gains.append((loss(p) + loss(q)) / 2 - loss(result))
        np.testing.assert_allclose(gain_bounds(p, q, result), [min(gains), max(gains)])
