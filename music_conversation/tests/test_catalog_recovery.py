import unittest
from music_conversation.experimental_engine import MusicEngine


class TestCatalogRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MusicEngine()

    def test_artist_outside_m6(self):
        s = self.engine.session()
        s.turn("Z6ZZACB6")
        r = self.engine.reply(s, "Chỉ nghe nhạc của Mỹ Tâm", generate=None)
        self.assertTrue(r["items"])
        self.assertTrue(all("Mỹ Tâm" in x["artist"] for x in r["items"]))
        self.assertTrue(any(x["candidate_source"] == "catalog" for x in r["items"]))

    def test_quantity_and_exclusion(self):
        s = self.engine.session()
        s.turn("Z9ZC66CW")
        r = self.engine.reply(s, "Chỉ 3 bài nhạc Việt không remix", generate=None)
        self.assertEqual(len(r["items"]), 3)
        self.assertTrue(all("remix" not in x["title"].lower() for x in r["items"]))

    def test_block_title(self):
        s = self.engine.session()
        s.turn("Z860A6I9")
        r = s.turn('Đừng gợi ý bài "Bước Qua Nhau"')
        self.assertEqual(r["status"], "feedback")
        self.assertIn("Z6ZZACB6", r["excluded_ids"])
        self.assertNotIn("Z6ZZACB6", r["seed_ids"])
