import unittest
from assistant.engine import MusicEngine


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine(legacy=True)

    def test_non_ready(self):
        self.assertEqual(self.engine.retrieve(self.engine.session().turn("???")), ([], []))

    def test_retrieval(self):
        c = self.engine.session()
        state = c.turn("Z6ZZACB6")
        raw, pool = self.engine.retrieve(state)
        self.assertEqual(len(raw), 100)
        self.assertEqual([r["track_id"] for r in pool], [r["track_id"] for r in raw[:20]])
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
        self.assertEqual([x["retrieval_rank"] for x in r["items"]], list(range(20, 10, -1)))
        self.assertEqual([x["final_rank"] for x in r["items"]], list(range(1, 11)))
        json.dumps(r, allow_nan=False)
        second = self.engine.reply(session, "chỉ nhạc Việt", generate=None)
        self.assertTrue(second["items"])
        self.assertTrue(all("tiếng Việt" in x["filter_reason"] for x in second["items"]))
        self.assertTrue(set(x["track_id"] for x in r["items"]).isdisjoint(x["track_id"] for x in second["items"]))
        empty = self.engine.reply(session, "sau 2098", generate=None)
        self.assertEqual(empty["status"], "shortfall")
        self.assertFalse(empty["items"])

    def test_scored_reply(self):
        from assistant.scoring import SMALL, KEYS
        import json
        from unittest.mock import patch
        with patch.object(self.engine, "score_model", SMALL), patch.object(self.engine, "alpha", .25):
            trace = {}
            r = self.engine.reply(self.engine.session(), "Z6ZZACB6",
                generate=lambda prompt,n,model: json.dumps({k:9 if k=="T" else 0 for k in KEYS[:n]}),
                trace=trace)
            self.assertEqual(r["mode"], "M9")
            self.assertEqual(r["items"][0]["track_id"], trace["pool"][-1])
            self.assertEqual(trace["scores"][-1], 9)
            r = self.engine.reply(self.engine.session(), "Z6ZZACB6",generate=lambda *_:"{}",trace=trace)
            self.assertEqual(r["mode"], "M7")
            baseline = self.engine.reply(self.engine.session(), "Z6ZZACB6", generate=None)
            self.assertEqual([x["track_id"] for x in r["items"]],
                             [x["track_id"] for x in baseline["items"]])
            self.assertNotIn("scores",trace)

    def test_failed_llm_uses_same_m7_order_as_default(self):
        def reply(generate):
            return self.engine.reply(self.engine.session(), "Z6ZZACB6", generate=generate)

        baseline = reply(None)
        failed = reply(lambda *_: "[1,1]")
        self.assertEqual(failed["mode"], "M7")
        self.assertEqual(failed["fallback"], "duplicate_id")
        self.assertEqual([r["track_id"] for r in failed["items"]],
                         [r["track_id"] for r in baseline["items"]])
