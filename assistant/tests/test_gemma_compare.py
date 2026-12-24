import unittest

from experiments.dialogue.gemma_compare import evaluate_row, summarize


class GemmaCompareTest(unittest.TestCase):
    def test_fallback_uses_m7_and_scores_same_pool(self):
        rows = [dict(track_id=str(i), title=str(i), artist="A" if i < 5 else "B", genre=[], release_year=None)
                for i in range(7)]
        finder = type("Finder", (), dict(rows=rows, lookup={r["track_id"]: i for i, r in enumerate(rows)}))
        metadata = lambda x: rows[int(x)]
        query = dict(id="q", seeds=["6"], targets=["5"], rankings=dict(M6=list("012345"), M7=list("012345")))
        result = evaluate_row(query, metadata, finder, lambda *_: "[1,1]")
        self.assertEqual(result["fallback"], "duplicate_id")
        self.assertEqual(result["rankings"]["M7"], result["rankings"]["M8"])
        self.assertEqual(summarize([result])["m8_minus_m7"]["ndcg10"]["mean"], 0)
