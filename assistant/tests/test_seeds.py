import unittest
from assistant.seeds import SeedFinder, matches


class TestSeeds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = SeedFinder()

    def find(self, text):
        return self.s.find(self.s.parse(text))

    def test_exact(self):
        for text in ("Bước Qua Nhau của Vũ.", "buoc qua nhau vu", "Z6ZZACB6"):
            self.assertEqual(self.find(text)["seed_ids"], ["Z6ZZACB6"])

    def test_alias(self):
        self.assertEqual(self.find("ZWZABA98")["seed_ids"], ["ZWZDZZZ8"])
        with self.assertRaises(ValueError):
            self.s.canonical("bad_id")

    def test_confirm(self):
        self.assertGreater(len(self.find("Em Gái Mưa")["choices"]), 1)
        r = self.find("Bước Qua Nhaau")
        self.assertEqual(r["status"], "confirm")
        self.assertFalse(r["seed_ids"])
        self.assertEqual(r["choices"][0]["track_id"], "Z6ZZACB6")

    def test_weak_mood(self):
        for text, mood in (("chạy bộ", "energetic"), ("Nhạc Việt để học bài", "relaxing")):
            r = self.find(text)
            self.assertEqual(r["status"], "confirm")
            self.assertEqual(len(r["choices"]), 3)
            for item in r["choices"]:
                row = self.s.rows[self.s.lookup[item["track_id"]]]
                self.assertIn(mood, row["predicted_moods"] or (row["mood"],))

    def test_constraints(self):
        q = self.s.parse("nhạc V-Pop sau 2018")
        result = self.s.find(q)
        self.assertEqual(len(result["choices"]), 3)
        for item in result["choices"]:
            row = self.s.rows[self.s.lookup[item["track_id"]]]
            self.assertIn("vpop", row["genres"])
            self.assertGreater(row["year"], 2018)
        self.assertFalse(matches({"genres": set()}, {"exclude_genres": ["rock"]}))

    def test_no_guess(self):
        for text in ("???", "XXNOTFOUND99", "chỉ nhạc rock, không rock"):
            self.assertEqual(self.find(text)["status"], "clarify")
