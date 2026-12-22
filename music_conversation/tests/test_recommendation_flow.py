import unittest
from unittest.mock import patch

from music_conversation.engine import MusicEngine
from music_conversation import lab


class TestRecommendationFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine()

    def test_constraints_and_session(self):
        session = self.engine.session()
        first = self.engine.reply(session, "Chỉ 3 bài nhạc Việt không rap")
        self.assertEqual(first["mode"], "rule_based")
        self.assertEqual(len(first["items"]), 3)
        for row in first["items"]:
            track = self.engine.finder.rows[self.engine.finder.lookup[row["track_id"]]]
            self.assertIn("vi", track["language"])
            self.assertNotIn("rap", track["genres"])
        second = self.engine.reply(session, "Cho thêm 3 bài")
        self.assertTrue(set(r["track_id"] for r in first["items"]).isdisjoint(
            r["track_id"] for r in second["items"]))

    def test_no_external_model(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network call")):
            result = self.engine.reply(self.engine.session(), "Z6ZZACB6")
        self.assertTrue(result["items"])

    def test_web_search_and_compare(self):
        with patch.object(lab, "engine", return_value=self.engine):
            self.assertTrue(lab.search("Bước Qua Nhau", {}))
            with patch.object(lab, "models", return_value={"m1": self.engine.model.rank}):
                rows = lab.compare(["Z6ZZACB6"], ["item_knn"], 3)
                self.assertIn("Item-KNN", rows)
