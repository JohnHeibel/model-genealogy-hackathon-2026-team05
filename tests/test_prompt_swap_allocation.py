import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.prompt_swap.domain_allocation import adjust_ranks, tilt, write_new


class DomainAllocationTests(unittest.TestCase):
    def test_capped_tilt_preserves_each_teacher_total(self):
        base = np.repeat([[0.99], [0.98], [0.45], [0.0]], 8, axis=1)
        evidence = np.repeat([[1.0], [-0.5], [-0.5], [0.0]], 8, axis=1)
        updated = tilt(base, evidence, 0.99)
        np.testing.assert_allclose(
            updated.sum(axis=0), base.sum(axis=0), atol=1e-12, rtol=0
        )
        self.assertLessEqual(updated.max(), 0.99)
        np.testing.assert_array_equal(updated[-1], base[-1])

    def test_rank_only_preserves_confidence_values_and_changes_order(self):
        base = np.repeat([[0.29], [0.30], [0.31], [0.32]], 8, axis=1)
        swap = np.repeat([[1.0], [0.5], [-0.5], [-1.0]], 8, axis=1)
        out = adjust_ranks(base, swap, np.zeros_like(swap), 0.99, True)
        np.testing.assert_array_equal(out, base[::-1])
        np.testing.assert_array_equal(
            adjust_ranks(base, swap * 0, swap * 0, 0.99, True), base
        )

    def test_retry_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.json"
            write_new(path, {"p": 0.2})
            write_new(path, {"p": 0.2})
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_new(path, {"p": 0.8})
            self.assertEqual(original, path.read_bytes())
