import unittest
from unittest.mock import Mock

from recommendation.recommender import MusicRecommender
from recommendation.verify import verify


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.model = MusicRecommender.__new__(MusicRecommender)
        self.model.ids = list("ABC")
        self.model.tracks = [{"track_id": t} for t in self.model.ids]
        self.model.catalog = set(self.model.ids)
        self.model.lookup = {"A": 0, "alias": 0, "B": 1, "C": 2}
        self.model.rank = Mock(return_value=[("A", 1), ("B", .5), ("B", .3), ("C", .1)])

    def test_alias_dedup_and_exclusion(self):
        rows = self.model.recommend(["alias", "A"])
        self.model.rank.assert_called_once_with(["A"])
        self.assertEqual(rows, [{"track_id": "B", "score": .5, "rank": 1},
                                {"track_id": "C", "score": .1, "rank": 2}])
        self.assertEqual(self.model.recommend(["A"], 1), rows[:1])

    def test_input_guard(self):
        self.assertEqual(self.model.recommend([]), [])
        with self.assertRaises(TypeError):
            self.model.recommend("A")
        with self.assertRaises(ValueError):
            self.model.recommend(["a"])
        for value in (True, 0, 101, 2.5):
            with self.assertRaises(ValueError):
                self.model.recommend(["A"], value)
        self.model.rank.assert_not_called()

    def test_source_metadata(self):
        self.model.tracks = [dict(track_id="A", title="Song", artist_normalized="",
                                  artist="Artist", url_basis="zing", page_url="link",
                                  genre="Pop | Tết", release_year="2020")]
        data = self.model.metadata("alias")
        self.assertEqual(data["track_id"], "A")
        self.assertEqual(data["genre"], ["Pop", "Tết"])
        self.assertEqual(data["release_year"], 2020)
        self.assertEqual(data["zing_url"], "link")
        self.model.tracks[0].update(genre="", release_year="", url_basis="video_id")
        data = self.model.metadata("A")
        self.assertEqual(data["genre"], [])
        self.assertIsNone(data["release_year"])
        self.assertIsNone(data["zing_url"])

    def test_display_preserves_rank(self):
        self.model.metadata = Mock(side_effect=lambda t: {"track_id": t, "title": t})
        rows = self.model.suggest(["alias"], top_k=1)
        self.assertEqual(rows, [dict(track_id="B", title="B", rank=1, score=.5)])
        self.assertEqual(self.model.suggest([]), [])
        self.model.metadata.assert_called_once_with("B")

    def test_unknown_manifest(self):
        from recommendation.verify import check_manifest, ROOT
        with self.assertRaisesRegex(ValueError, "Unknown V6 manifest"):
            check_manifest(ROOT / "requirements.txt", "unrecognized")

    def test_changed_embedding(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from recommendation.verify import check_manifest, digest

        with TemporaryDirectory() as folder:
            data = Path(folder) / "data"
            data.mkdir()
            vector = data / "vector.npy"
            vector.write_bytes(b"original")
            manifest = data / "manifest.json"
            manifest.write_text(json.dumps({"sha256": {"data/vector.npy": digest(vector)}}))
            expected = digest(manifest)
            self.assertEqual(check_manifest(manifest, expected), expected)
            vector.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Data mismatch"):
                check_manifest(manifest, expected)

    def test_evidence(self):
        from scripts.validate_zing_only import main
        main()
