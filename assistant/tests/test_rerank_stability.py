import unittest

from experiments.dialogue.rerank_stability import compare


class StabilityTest(unittest.TestCase):
    def test_paired_runs(self):
        a = [dict(id="q", metrics={"M7": {"ndcg10": .5}, "M8": {"ndcg10": .4}}, fallback=None)]
        b = [dict(id="q", metrics={"M7": {"ndcg10": .5}, "M8": {"ndcg10": .5}}, fallback="timeout")]
        result = compare(a, b)
        self.assertEqual(result["same_ndcg"], 0)
        self.assertEqual(result["repeat_fallbacks"], 1)
        self.assertAlmostEqual(result["repeat_minus_first"]["mean"], .1)
        with self.assertRaises(ValueError):
            compare(a, [])
