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

    def test_reply(self):
        import json
        session = self.engine.session()
        self.assertEqual(self.engine.reply(session, "Em Gái Mưa")["status"], "confirm")
        r = self.engine.reply(session, "chọn 1", generate=lambda _, n: json.dumps(list(range(n, 0, -1))))
        self.assertEqual(r["mode"], "M8")
        self.assertEqual([x["rank_tv2"] for x in r["items"]], list(range(20, 10, -1)))
        self.assertEqual([x["rank_tv3"] for x in r["items"]], list(range(1, 11)))
        json.dumps(r, allow_nan=False)
        second = self.engine.reply(session, "chỉ nhạc Việt", generate=None)
        self.assertTrue(second["items"])
        self.assertTrue(all("tiếng Việt" in x["reason_tv3"] for x in second["items"]))
        self.assertTrue(set(x["track_id"] for x in r["items"]).isdisjoint(x["track_id"] for x in second["items"]))
        empty = self.engine.reply(session, "sau 2098", generate=None)
        self.assertEqual(empty["status"], "shortfall")
        self.assertFalse(empty["items"])
