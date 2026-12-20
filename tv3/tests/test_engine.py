import unittest
from tv3.engine import MusicEngine


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine()

    def test_non_ready(self):
        self.assertEqual(self.engine.retrieve(self.engine.session().turn("???")), ([], []))

    def test_retrieval(self):
        c = self.engine.session()
        state = c.turn("Z6ZZACB6")
        raw, pool = self.engine.retrieve(state)
        self.assertEqual(len(raw), 100)
        self.assertEqual(pool, raw[:20])
        self.assertTrue(all(r["reason"] and r["evidence"] for r in pool))
        c.record([r["track_id"] for r in pool[:10]])
        state = c.turn("chỉ nhạc Việt sau 2015")
        _, filtered = self.engine.retrieve(state)
        self.assertTrue(filtered)
        for r in filtered:
            self.assertNotIn(r["track_id"], state["excluded_ids"])
            self.assertGreater(r["release_year"], 2015)
            self.assertEqual(self.engine.finder.rows[self.engine.finder.lookup[r["track_id"]]]["language"], {"vi"})
