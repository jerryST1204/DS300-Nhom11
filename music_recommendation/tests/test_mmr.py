import unittest

from music_recommendation.models.mmr import MMR
from music_recommendation.evaluator import evaluate_validation


class MMRTests(unittest.TestCase):
    def setUp(self):
        self.model = MMR(list("ABC"), [[2, 0], [3, 0], [0, 1]], [True] * 3)
        self.rows = [("A", 3), ("B", 2), ("C", 1)]

    def test_baseline_and_diversification(self):
        self.assertEqual(self.model.rerank(self.rows, 1), self.rows)
        for weight in (0, 0.25, 0.5, 0.75, 0.9):
            ids = [t for t, _ in self.model.rerank(self.rows, weight)]
            self.assertCountEqual(ids, list("ABC"))
            self.assertEqual(ids[0], "A")
        self.assertEqual(self.model.rerank(self.rows, 0.25)[1][0], "C")
        self.assertEqual(self.model.rerank(self.rows, 0.9)[1][0], "B")

    def test_diversity(self):
        self.assertAlmostEqual(self.model.diversity_at_10("ABC"), 2 / 3)
        self.assertEqual(self.model.diversity_at_10("AB"), 0)
        self.assertEqual(self.model.diversity_at_10("AC"), 1)
        self.assertEqual(self.model.diversity_at_10("A"), 0)

    def test_empty_and_tied(self):
        self.assertEqual(self.model.rerank([], 0.5), [])
        rows = self.model.rerank([("B", 1), ("A", 1), ("C", 1)], 0.5)
        self.assertEqual([t for t, _ in rows], ["B", "C", "A"])
        with self.assertRaises(ValueError):
            self.model.rerank(self.rows, 1.1)

    def test_macro_includes_empty(self):
        queries = [dict(split="val", seed_ids=[s], excluded_ids=[s], target_ids=["C"])
                   for s in "AB"]
        metrics = evaluate_validation(lambda seeds: self.rows if seeds == ["A"] else [],
                                      queries, list("ABC"), diversity=self.model.diversity_at_10)
        self.assertEqual(metrics["ild@10"], 0.5)
