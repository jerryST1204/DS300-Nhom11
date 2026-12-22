import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from music_recommendation.final_eval import checked_queries, write_once


class FinalTests(unittest.TestCase):
    def test_overwrite_blocked(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "result.json"
            write_once(file, {"original": True})
            with self.assertRaises(FileExistsError):
                write_once(file, {})
            self.assertIn("original", file.read_text())

    def test_split_and_leakage_guards(self):
        ids = list(range(158))
        mapping = {"train": [], "test": ids}
        queries = [dict(playlist_id=i, split="test", seed_ids=list("ABC"),
                        excluded_ids=list("ABC"), target_ids=["D"]) for i in ids]
        self.assertEqual(checked_queries(mapping, queries, "test"), queries)
        with self.assertRaises(ValueError):
            checked_queries(mapping, queries[:-1], "test")
        with self.assertRaises(ValueError):
            checked_queries(mapping, queries[::-1], "test")
        queries[0]["target_ids"] = ["A"]
        with self.assertRaises(ValueError):
            checked_queries(mapping, queries, "test")
