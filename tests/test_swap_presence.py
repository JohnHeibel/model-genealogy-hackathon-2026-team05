import unittest

import numpy as np

from experiments.award_ensemble_c2.swap_presence import CAPS, TEACHERS, fit_parameters


class SwapPresenceTests(unittest.TestCase):
    def test_partially_used_teacher_contributes_only_its_absent_domains(self):
        # Teacher zero is used for reasoning and IF, teacher one for every domain.
        labels = {
            c: {
                t: t == TEACHERS[1] or (i % 2 == 0 and t == TEACHERS[0])
                for t in TEACHERS
            }
            for i, c in enumerate(CAPS)
        }
        row = {"labels": labels, "split": "public", "weights_only": False}
        ranks = np.zeros((len(CAPS), len(TEACHERS), 2))
        ranks[:, 0] = [[0.9, 1.0], [0.2, 0.3], [-1.0, -0.9], [0.4, 0.5]]
        # A second recipe has this teacher absent in one domain. It gets the same
        # weight as the first recipe despite differing numbers of usable domains.
        labels2 = {c: dict(r) for c, r in labels.items()}
        labels2["agentic"][TEACHERS[0]] = True
        ranks2 = ranks.copy()
        ranks2[1, 0] = [0.7, 0.8]
        cal = fit_parameters(
            {"first": ranks, "second": ranks2},
            {"first": row, "second": {**row, "labels": labels2}},
        )
        np.testing.assert_allclose(cal["mean"][0], [0.5, 0.6])
        self.assertEqual(cal["observed"][1], [False, False])
