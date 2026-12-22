import unittest
from music_conversation.score_relevance import score, paired


class TestPaired(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(paired([0, 1], [1, 1])["losses"], 1)
        self.assertEqual(paired([1, 1], [0, 0])["ci95"], [1, 1])

    def test_paired(self):
        ids = list(range(20))
        r = dict(playlist_id="test", seeds=[21], m7=ids, m8=ids[::-1], same_artist=[19],
                 artist="A", fallback=None, ms=1)
        q = dict(playlist_id="test", seed_ids=[21], target_ids=[19], excluded_ids=[21])
        out = score([r], [q])["overall"]["ndcg10"]
        self.assertEqual((out["m7"], out["artist_first"], out["m8"]), (0, 1, 1))
        r.update(fallback="timeout", m8=ids)
        self.assertEqual(score([r], [q])["overall"]["ndcg10"]["m8_minus_m7"]["ties"], 1)
        r["m8"] = [19]*20
        with self.assertRaises(AssertionError):
            score([r], [q])
