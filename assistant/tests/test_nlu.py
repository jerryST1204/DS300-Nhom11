import json
import unittest
import unicodedata
from unittest.mock import patch

from assistant.nlu import MusicNLU


class TestNLU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlu = MusicNLU()

    def test_combined(self):
        r = self.nlu.parse("Nhạc Việt buồn, nhẹ nhàng, giống nhạc của Vũ., không nghe rap và ưu tiên bài sau năm 2020.")
        self.assertEqual(r["similar_artists"], ["Vũ."])
        self.assertEqual(r["hard_constraints"], {"language": ["vi"], "exclude_genres": ["rap"]})
        self.assertEqual(r["soft_preferences"], {"mood": ["sad", "gentle"], "year_min": 2021})
        self.assertEqual(json.loads(json.dumps(r)), r)

    def test_unicode(self):
        for t in ("Nhạc Việt để học bài", "nhac viet de hoc bai", unicodedata.normalize("NFD", "NHẠC VIỆT ĐỂ HỌC BÀI")):
            self.assertEqual(self.nlu.parse(t)["soft_preferences"], {"context": ["study"]})
            self.assertEqual(self.nlu.parse(t)["hard_constraints"], {"language": ["vi"]})

    def test_listening_context_and_constraints(self):
        q = self.nlu.parse("Nhạc để làm bài lúc khuya.")
        self.assertEqual(q["intent"], "recommend")
        self.assertEqual(set(q["soft_preferences"]["context"]), {"study", "night"})
        q = self.nlu.parse("Nhạc Việt sau 2020, tránh rap.")
        self.assertEqual(q["hard_constraints"], {"language": ["vi"], "year_min": 2021, "exclude_genres": ["rap"]})

    def test_genre_phrase_boundaries(self):
        self.assertEqual(self.nlu.parse("phối hợp tất cả các thể loại bài hát pop")["hard_constraints"],
                         {"genres": ["pop"]})
        self.assertEqual(self.nlu.parse("hãy cùng nghe một vài bài indie rock được không")["hard_constraints"],
                         {"genres": ["indie_rock"]})
        self.assertNotIn("artists", self.nlu.parse("phát nhạc từ danh sách nhạc rock của tôi")["hard_constraints"])

    def test_catalog(self):
        r = self.nlu.parse("Bước Qua Nhau của Vũ.")
        self.assertEqual(r["titles"], ["Bước Qua Nhau"])
        self.assertEqual(r["hard_constraints"]["artists"], ["Vũ."])
        self.assertIn("Sơn Tùng M-TP", self.nlu.parse("nhạc của son tung m tp")["hard_constraints"]["artists"])

    def test_titles(self):
        r = self.nlu.parse("Bài hát Đừng Làm Trái Tim Anh Đau của Sơn Tùng M-TP")
        self.assertEqual(r["hard_constraints"], {"artists": ["Sơn Tùng M-TP"]})
        self.assertTrue(r["titles"])
        self.assertFalse(self.nlu.parse('nghe "Đừng nghe rap"')["hard_constraints"])

    def test_year(self):
        for t, expected in [("từ năm 1998 đến 2003", (1998, 2003)), ("trước 2010", (None, 2009)),
                            ("năm 2008", (2008, 2008)), ("từ 2015", (2015, None))]:
            r = self.nlu.parse(t)["hard_constraints"]
            self.assertEqual((r.get("year_min"), r.get("year_max")), expected)

    def test_negative(self):
        self.assertEqual(self.nlu.parse("nhạc không lời")["hard_constraints"], {"genres": ["instrumental"]})
        self.assertEqual(self.nlu.parse("tránh rock và jazz, chỉ nghe pop")["hard_constraints"],
                         {"genres": ["pop"], "exclude_genres": ["rock", "jazz"]})
        self.assertEqual(self.nlu.parse("đừng nghe nhạc của Đen Vâu")["hard_constraints"],
                         {"exclude_artists": ["Đen Vâu"]})

    def test_conflict(self):
        for t in ("chỉ rock nhưng không rock", "sau 2019 trước 2016"):
            self.assertEqual(self.nlu.parse(t)["intent"], "clarify")

    def test_intent(self):
        for t, key in [("làm lại từ đầu", "reset"), ("thích bài này", "like"),
                       ("không thích bài này", "dislike"), ("gợi ý tiếp nhé", "more"),
                       ("đổi sang jazz", "update"), ("???", "clarify")]:
            self.assertEqual(self.nlu.parse(t)["intent"], key, t)

    def test_more(self):
        for text in ("Có thể cho mình vài lựa chọn nữa chứ?", "Còn bản nào khác nữa không nhỉ?"):
            self.assertEqual(self.nlu.parse(text)["intent"], "more")

    def test_scope(self):
        self.assertEqual(self.nlu.parse("không nghe jazz mà thích pop")["hard_constraints"],
                         {"exclude_genres": ["jazz"], "genres": ["pop"]})

    def test_input(self):
        for t in (None, " ", "x"*1001):
            with self.assertRaises(ValueError):
                self.nlu.parse(t)

    @patch("assistant.nlu.urlopen")
    def test_llm(self, api):
        self.nlu.parse("nhạc Anh", use_llm=True)
        api.assert_not_called()
        api.side_effect = TimeoutError
        self.assertEqual(self.nlu.parse("???", use_llm=True)["intent"], "clarify")
        api.side_effect = None
        for reply in ("bad", '{"intent":"reset"}', '{"intent":"more"}'):
            api.return_value.__enter__.return_value.read.return_value = json.dumps({"response": reply})
            self.assertEqual(self.nlu.parse("???", use_llm=True)["intent"], "more" if "more" in reply else "clarify")
