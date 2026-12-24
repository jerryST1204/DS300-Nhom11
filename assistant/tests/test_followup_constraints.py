import unittest

from assistant.conversation import Conversation
from assistant.seeds import SeedFinder


class FollowupConstraintsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.finder = SeedFinder()

    def setUp(self):
        self.session = Conversation(self.finder)

    def test_replace_language_and_year(self):
        self.session.turn("Gợi ý nhạc Việt sau 2020, tránh rap")
        r = self.session.turn("Đổi sang nhạc Anh trước 2010")
        self.assertEqual(r["status"], "ready")
        self.assertEqual(r["hard_constraints"],
                         {"language": ["en"], "year_max": 2009, "exclude_genres": ["rap"]})

    def test_remove_language(self):
        self.session.turn("Gợi ý nhạc Việt, tránh rap")
        r = self.session.turn("Không cần nhạc Việt nữa")
        self.assertEqual(r["status"], "ready")
        self.assertFalse(r["hard_constraints"].get("language"))
        self.assertEqual(r["hard_constraints"]["exclude_genres"], ["rap"])

    def test_update_artist_to_exclusion(self):
        self.session.turn("Gợi ý nhạc của Mỹ Tâm")
        r = self.session.turn("Không nghe Mỹ Tâm nữa")
        self.assertEqual(r["status"], "ready")
        self.assertFalse(r["hard_constraints"].get("artists"))
        self.assertIn("Mỹ Tâm", r["hard_constraints"]["exclude_artists"])

    def test_conflict_does_not_mutate_session(self):
        self.session.turn("Gợi ý nhạc Việt không rap")
        before = self.session.output("ready")
        self.assertEqual(self.session.turn("Cho thêm 5 bài, chỉ rap")["status"], "clarify")
        self.assertEqual(self.session.output("ready"), before)

    def test_add_genre_and_replace_year(self):
        self.session.turn("Gợi ý nhạc pop sau 2020")
        r = self.session.turn("Thêm jazz")
        self.assertEqual(set(r["hard_constraints"]["genres"]), {"pop", "jazz"})
        r = self.session.turn("Đổi sang trước 2010")
        self.assertEqual(r["hard_constraints"]["year_max"], 2009)
        self.assertNotIn("year_min", r["hard_constraints"])

    def test_reduce_mood(self):
        self.session.turn("Gợi ý nhạc buồn")
        r = self.session.turn("Bớt buồn hơn")
        self.assertNotIn("sad", r["soft_preferences"].get("mood", []))
        self.assertIn("sad", r["soft_preferences"]["exclude_mood"])

    def test_prefer_artist_after_exclusion(self):
        self.session.turn("Gợi ý nhạc của Mỹ Tâm")
        self.session.turn("Không nghe Mỹ Tâm nữa")
        r = self.session.turn("Ưu tiên Sơn Tùng M-TP")
        self.assertEqual(r["status"], "ready")
        self.assertIn("Sơn Tùng M-TP", r["soft_preferences"]["artists"])
        self.assertIn("Mỹ Tâm", r["hard_constraints"]["exclude_artists"])

    def test_remove_field_and_change_quantity(self):
        self.session.turn("Gợi ý 3 bài nhạc Việt sau 2020, tránh rap")
        r = self.session.turn("Bỏ giới hạn năm")
        self.assertNotIn("year_min", r["hard_constraints"])
        self.assertEqual(r["hard_constraints"]["exclude_genres"], ["rap"])
        r = self.session.turn("Không cần giới hạn ngôn ngữ nữa")
        self.assertNotIn("language", r["hard_constraints"])
        r = self.session.turn("Chỉ lấy 2 bài")
        self.assertEqual((r["status"], r["quantity"]), ("ready", 2))

    def test_either_language_and_additive_negation(self):
        self.session.turn("Gợi ý nhạc Việt")
        r = self.session.turn("Nhạc Việt hoặc Anh đều được")
        self.assertEqual(set(r["hard_constraints"]["language"]), {"vi", "en"})
        self.session.turn("Đổi sang nhạc pop")
        r = self.session.turn("Không chỉ pop mà còn jazz")
        self.assertEqual(set(r["hard_constraints"]["genres"]), {"pop", "jazz"})

    def test_personal_playlist_does_not_become_genre(self):
        self.session.turn("Gợi ý nhạc Việt")
        before = self.session.output("ready")
        r = self.session.turn("Phát nhạc từ danh sách nhạc rock của tôi")
        self.assertEqual(r["status"], "clarify")
        self.assertEqual(self.session.output("ready"), before)
