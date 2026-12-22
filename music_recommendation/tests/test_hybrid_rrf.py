import unittest

from music_recommendation.models.hybrid_rrf import HybridRRF


def source(ids):
    return lambda seeds: ((t, 1000) for t in ids)


class HybridTests(unittest.TestCase):
    def test_filter_before_rank_and_sum(self):
        model = HybridRRF("SABC", [source("SAAB"), source("CB")])
        result = model.recommend(["S"], 10)
        self.assertEqual([t for t, _ in result], ["B", "A", "C"])
        self.assertAlmostEqual(result[0][1], 2 / 12)
        self.assertAlmostEqual(result[1][1], 1 / 11)

    def test_missing_sources(self):
        model = HybridRRF("ABC", [source(""), source(""), source("BC"), source("C")])
        self.assertEqual(model.recommend(["A"], 60)[0][0], "C")
        self.assertEqual(HybridRRF("ABC", [source("")]).recommend(["A"], 60), [])

    def test_source_cutoff_and_final_limit(self):
        ids = [str(i) for i in range(201)]
        model = HybridRRF(ids, [source(ids), source(ids[100:])])
        rows = model.recommend([], 30)
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[:2], [("0", 1 / 31), ("100", 1 / 31)])
