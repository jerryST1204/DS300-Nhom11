import unittest

from scipy.sparse import csr_matrix

from music_recommendation.evaluator import evaluate_validation, hit_rate_at_k, ndcg_at_k, recall_at_k, top_100
from music_recommendation.models.popularity import MostPopular


class EvaluationTests(unittest.TestCase):
    def test_popularity(self):
        train = csr_matrix([[1, 1, 0, 0], [0, 1, 1, 0]])
        model = MostPopular(train, ["Z", "B", "A", "C"])
        self.assertEqual(model.recommend(["B"]), [("B", 2), ("Z", 1), ("A", 1), ("C", 0)])

    def test_metrics(self):
        rec = list("AFCGH")
        targets = list("ABCDE")
        self.assertEqual(recall_at_k(rec, targets, 5), 0.4)
        self.assertEqual(recall_at_k(rec, targets, 2), 0.2)
        self.assertEqual(hit_rate_at_k(rec, targets, 5), 1)
        self.assertEqual(ndcg_at_k(rec, ["C"], 5), 0.5)
        self.assertEqual(ndcg_at_k(targets, targets, 3), 1)
        for metric in (recall_at_k, hit_rate_at_k, ndcg_at_k):
            self.assertEqual(metric([], targets, 10), 0)
            self.assertEqual(metric(rec, [], 10), 0)

    def test_filter_before_cutoff(self):
        catalog = {str(i) for i in range(102)}
        candidates = [("1", 999)] + [(str(i), 102 - i) for i in range(102)]
        rows = top_100(candidates, ["0"], catalog)
        self.assertEqual(rows[0], {"track_id": "1", "score": 999, "rank": 1})
        self.assertEqual([r["track_id"] for r in rows], [str(i) for i in range(1, 101)])

    def test_macro_includes_empty_results(self):
        queries = [
            dict(split="val", seed_ids=["A"], excluded_ids=["A"], target_ids=["B", "C"]),
            dict(split="val", seed_ids=["B"], excluded_ids=["B"], target_ids=["A"]),
        ]

        def recommend(seeds):
            return [("B", 2)] if seeds == ["A"] else []

        result = evaluate_validation(recommend, queries, list("ABC"))
        self.assertEqual(result["recall@100"], 0.25)
        self.assertEqual(result["hit_rate@10"], 0.5)
        self.assertEqual(result["catalog_coverage@100"], 1 / 3)
        with self.assertRaises(ValueError):
            evaluate_validation(recommend, [{"split": "test"}], list("ABC"))
