import unittest
from unittest.mock import patch
from music_conversation.experimental_engine import MusicEngine
from music_conversation.profile import Profile
from music_conversation.semantic import semantic_search


class TestFinalIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = MusicEngine()

    def test_cold_start(self):
        c = self.e.session()
        r = self.e.reply(c, "Gợi ý 5 bài nhạc Việt", generate=None)
        self.assertEqual(len(r["items"]), 5)
        self.assertEqual(r["fallback"], "cold_start")
        self.assertTrue(all(x["candidate_source"] == "catalog" for x in r["items"]))

    def test_allow_add(self):
        c = self.e.session()
        c.turn("Z6ZZACB6")
        c.turn("Không rap")
        self.assertFalse(c.turn("Giờ nghe rap cũng được")["hard_constraints"].get("exclude_genres"))
        c.turn("Chỉ tiếng Việt")
        self.assertEqual(c.turn("Thêm cả tiếng Anh")["hard_constraints"]["language"], ["vi", "en"])

    def test_unsupported_constraints(self):
        for query in ("Nhạc Việt của ca sĩ nữ", "Bước Qua Nhau của Nobody Unknown",
                      "Bước Qua Nhau của Mỹ Tâm", "Chỉ 0 bài nhạc Việt"):
            self.assertEqual(self.e.session().turn(query)["status"], "clarify", query)

    def test_playlist_sizes_and_feedback(self):
        p = Profile(self.e)
        p.event("Z6ZZACB6", "like")
        for n in (5, 10, 15, 20, 30, 50):
            rows = p.generate([], n)
            ids = [r["track_id"] for r in rows]
            self.assertEqual(len(ids), n)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertNotIn("Z6ZZACB6", ids)
        banned = ids[0]
        p.event(banned, "dislike")
        self.assertNotIn(banned, [r["track_id"] for r in p.generate([], 50)])
        p.event(banned, "like")
        self.assertNotIn(banned, p.disliked)
        a = p.next("Z6ZZACB6")[0]["track_id"]
        b = p.next("Z6ZZACB6")[0]["track_id"]
        self.assertNotEqual(a, b)

    def test_large_request_and_no_llm(self):
        c = self.e.session()
        c.turn("Z6ZZACB6")
        r = self.e.reply(c, "Chỉ 50 bài", generate=lambda *_: self.fail("LLM called"))
        self.assertEqual(len(r["items"]), 50)
        self.assertEqual(r["fallback"], "rerank_limit")

    def test_semantic_filter(self):
        import numpy as np
        with patch("music_conversation.semantic.embed", side_effect=lambda texts: np.ones((len(texts), 4), dtype=np.float32)/2):
            from music_conversation.semantic import vectors
            vectors.cache_clear()
            ids = semantic_search(self.e.finder, "nhạc Việt", 3, allowed={"Z6ZZACB6"})
            self.assertEqual(ids, ["Z6ZZACB6"])
            vectors.cache_clear()

