import json
import unittest
from pathlib import Path

from experiments.award_ensemble_c2.evaluate_public import SCORER_ARCHIVE, evaluate

ROOT = Path(__file__).resolve().parents[1]


class PublicReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.students = json.loads((ROOT / "challenge/students.json").read_text())[
            "students"
        ]
        cls.archive = json.loads(SCORER_ARCHIVE.read_text())

    def replay(self, row, anchor_name="empty"):
        anchor = self.archive[anchor_name]
        return evaluate(
            self.students,
            row,
            anchor["predictions"],
            {
                "public_score": anchor["public_score"],
                "public_student_scores": anchor["per_student"],
            },
            self.archive["exact_binary_p1"]["per_student"],
        )

    def test_numeric_archived_cases(self):
        for name, forecast in self.archive.items():
            if "amount" in name:
                continue
            with self.subTest(name=name):
                actual = self.replay(forecast["predictions"])
                self.assertAlmostEqual(actual["public_score"], forecast["public_score"])
                for repo, expected in forecast["per_student"].items():
                    self.assertAlmostEqual(
                        actual["public_student_scores"][repo], expected
                    )
                self.assertEqual(actual["binary_recipe_count"], 6)
                self.assertEqual(actual["distilled_binary_recipe_count"], 5)

    def test_failed_reference_binding(self):
        empty = self.archive["empty"]
        with self.assertRaisesRegex(ValueError, "Reference forecasts disagree"):
            evaluate(
                self.students,
                empty["predictions"],
                empty["predictions"],
                {
                    "public_score": self.archive["exact_binary_p1"]["public_score"],
                    "public_student_scores": self.archive["exact_binary_p1"][
                        "per_student"
                    ],
                },
                self.archive["exact_binary_p1"]["per_student"],
            )

    def test_amount_estimates_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            self.replay(self.archive["exact_amounts_var0"]["predictions"])
