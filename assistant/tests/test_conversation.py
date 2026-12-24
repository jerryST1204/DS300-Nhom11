import unittest
from assistant.conversation import Conversation
from assistant.seeds import SeedFinder


class TestConversation(unittest.TestCase):
    def test_more_after_category_without_seed(self):
        from assistant.engine import MusicEngine
        engine = MusicEngine(legacy=True, adaptive=True)
        c = engine.session()
        first = engine.reply(c, "Nhạc Việt sau 2020, tránh rap, cho lúc làm bài", generate=None)
        second = engine.reply(c, "Cho thêm 5 bài, đừng trùng lần trước", generate=None)
        self.assertEqual(second["status"], "ready")
        self.assertEqual(len(second["items"]), 5)
        self.assertEqual(second["hard_constraints"], first["hard_constraints"])
        self.assertFalse({x["track_id"] for x in first["items"]} & {x["track_id"] for x in second["items"]})
    @classmethod
    def setUpClass(cls):
        cls.finder = SeedFinder()

    def setUp(self):
        self.c = Conversation(self.finder)

    def test_context(self):
        r = self.c.turn("nhạc Việt buồn")
        self.assertEqual(r["status"], "confirm")
        self.assertEqual(self.c.turn("chọn 9")["status"], "clarify")
        self.assertEqual(self.c.turn("chọn bài 2")["seed_ids"], [r["choices"][1]["track_id"]])
        self.c.turn("nhẹ nhàng hơn")
        self.c.turn("không rap")
        r = self.c.turn("đổi sang tiếng Anh")
        self.assertEqual(r["hard_constraints"], {"language": ["en"], "exclude_genres": ["rap"]})
        self.assertEqual(r["soft_preferences"]["mood"], ["sad", "gentle"])

    def test_pending_number(self):
        result = self.c.turn("nhạc của Mỹ Tâm")
        self.assertEqual(self.c.turn("2")["seed_ids"], [result["choices"][1]["track_id"]])

    def test_feedback(self):
        self.c.turn("Bước Qua Nhau của Vũ.")
        self.c.record(["ZW6OWZZZ", "Z7U00WDE"])
        self.assertEqual(self.c.turn("thích bài này")["status"], "clarify")
        self.assertEqual(self.c.turn("thích bài thứ 2")["seed_ids"][0], "Z7U00WDE")
        self.c.turn("bỏ qua bài thứ 2")
        r = self.c.turn("gợi ý tiếp nhé")
        self.assertEqual(r["seed_ids"], ["Z6ZZACB6"])
        self.assertFalse(r["liked_ids"])
        self.assertTrue({"ZW6OWZZZ","Z7U00WDE"} <= set(r["excluded_ids"]))
        self.assertEqual(self.c.turn("Z7U00WDE")["status"], "clarify")

    def test_record_atomic(self):
        self.c.turn("Z6ZZACB6")
        self.c.record(["Z7U00WDE"])
        for codes in (["Z7U00WDE"], ["Z6ZZACB6"], ["ZW6OWZZZ", "bad_id"], ["ZWZABA98","ZWZDZZZ8"]):
            with self.assertRaises(ValueError):
                self.c.record(codes)
        self.assertEqual(self.c.last, ["Z7U00WDE"])

    def test_reset_and_isolation(self):
        other = Conversation(self.finder)
        r = self.c.turn("Z6ZZACB6")
        r["seed_ids"].clear()
        self.assertEqual(self.c.seeds, ["Z6ZZACB6"])
        self.assertEqual(other.turn("gợi ý tiếp")["status"], "clarify")
        self.c.record(["ZW6OWZZZ"])
        self.c.turn("làm lại từ đầu")
        self.assertEqual(self.c.output("reset"), other.output("reset"))

    def test_contradiction(self):
        self.c.turn("Z6ZZACB6")
        self.c.turn("sau 2017")
        before = self.c.output("ready")
        self.assertEqual(self.c.turn("trước 2011")["status"], "clarify")
        self.assertEqual(self.c.output("ready"), before)
        self.assertEqual(self.c.turn("đổi sang trước 2011")["hard_constraints"], {"year_max": 2010})

    def test_artist_reference(self):
        r = self.c.turn("Bước Qua Nhau của Vũ.")
        self.assertEqual(r["status"], "ready")
        self.assertFalse(r["hard_constraints"])
        self.assertEqual(self.c.turn("Em Gái Mưa")["status"], "confirm")
        self.assertEqual(self.c.turn("chọn 1")["status"], "ready")

    def test_mood_disclosure_then_context(self):
        r = self.c.turn("Hôm nay tôi thấy vui")
        self.assertEqual(r["status"], "clarify")
        r = self.c.turn("nhạc V-Pop")
        self.assertEqual(r["status"], "confirm")
        self.assertIn("happy", r["soft_preferences"]["mood"])

    def test_exclude_artist(self):
        self.c.turn("Z6ZZACB6")
        r = self.c.turn("Loại bài của Mỹ Tâm")
        self.assertIn("Mỹ Tâm", r["hard_constraints"]["exclude_artists"])
        self.assertNotIn("artists", r["hard_constraints"])
