import unittest
from music_conversation.experimental_engine import MusicEngine, route
from music_conversation.catalog_retrieval import fuse_channels


class TestRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = MusicEngine(adaptive=True)

    def test_adaptive_simple(self):
        self.assertEqual(route({"soft_preferences": {}, "similar_artists": []}, True), "simple_query")
        c = self.e.session()
        r = self.e.reply(c, "Z6ZZACB6", generate=lambda *_: self.fail("LLM called"))
        self.assertEqual(r["fallback"], "simple_query")
        self.assertTrue(r["items"])

    def test_fusion_evidence_and_exclusion(self):
        state = self.e.session().turn("Z6ZZACB6")
        raw, pool = self.e.retrieve(state)
        ids = [r["track_id"] for r in pool[:3]]
        result = fuse_channels({"m6": ids, "semantic": ids[::-1]}, state,
                               self.e.finder, self.e.model, 3)
        self.assertEqual({r["track_id"] for r in result}, set(ids))
        self.assertTrue(all(set(r["evidence"]["channel_ranks"]) == {"m6", "semantic"} for r in result))
        self.assertNotIn("Z6ZZACB6", [r["track_id"] for r in result])

    def test_cold_start_categories(self):
        for query in ("Nhạc Việt không nghe rap", "Nhạc Anh cho buổi tiệc", "Nhạc của Mỹ Tâm"):
            reply = self.e.reply(self.e.session(), query, generate=None)
            self.assertTrue(reply["items"], query)
            self.assertEqual(reply["fallback"], "cold_start")

