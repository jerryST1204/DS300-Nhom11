import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recommendation.precompute import load_collaborative
from recommendation.recheck import paired, STUDIES
from recommendation.final_eval import LOCK


class RecheckTests(unittest.TestCase):
    def test_same_playlists(self):
        with self.assertRaises(ValueError):
            paired({"a": 0}, {"b": 1})
        result = paired({"a": 1, "b": 0}, {"b": 0, "a": 1}, boot=100, permutations=100)
        self.assertEqual(result["percentile_95"], [0, 0])
        self.assertEqual(result["two_sided_p"], 1)

    def test_replay_matches_validation(self):
        result = json.loads((STUDIES / "recheck.json").read_text(encoding="utf8"))["paired"]
        previous = json.loads((STUDIES / "validation.json").read_text(encoding="utf8"))
        for version in ("original", "metadata_m4"):
            self.assertAlmostEqual(result[version], previous[version]["full"]["m6"]["recall@100"])
        self.assertAlmostEqual(result["delta"], result["metadata_m4"] - result["original"])
        self.assertEqual(result["wins"] + result["losses"] + result["ties"], 341)

    def test_cache_rejection(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertIsNone(load_collaborative([], {}, folder))
            (folder / "warm.npz").write_bytes(b"broken")
            (folder / "manifest.json").write_text('{"inputs":{}}')
            with self.assertWarns(UserWarning):
                settings = json.loads(LOCK.read_text(encoding="utf8"))["settings"]
                self.assertIsNone(load_collaborative([], settings, folder))
