import unittest

import numpy as np

from recommendation.metadata_validation import metadata_vectors, tower_input
from recommendation.models.content_cosine import ContentCosine


class MetadataTests(unittest.TestCase):
    def test_validation_artifacts(self):
        import json
        from recommendation.final_eval import RECOMMENDATION, digest
        folder = RECOMMENDATION / "results/metadata"
        report = json.loads((folder / "validation.json").read_text(encoding="utf8"))
        training = report["m4_training"]
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["coverage"], {"genre": 25909, "release_year": 26493})
        checkpoint = folder / training["checkpoint"]
        self.assertEqual(digest(checkpoint), training["checkpoint_sha256"])
        with np.load(checkpoint) as saved:
            self.assertEqual(int(saved["epoch"]), training["best_epoch"])
            width = 1024 + sum(map(len, report["columns"].values()))
            self.assertEqual(saved["weights"].shape, (2, width, 64))
        metrics = report["metrics"]
        for row in metrics.values():
            self.assertEqual(row["queries"], 341)
        for variant in ("", "+m3", "+m4", "+both"):
            for key in ("recall@100", "unique_tracks@100"):
                self.assertEqual(metrics["m5" + variant][key], metrics["m6" + variant][key])

    def setUp(self):
        self.tracks = [
            {"genre": "Pop | Ballad | Pop", "release_year": "2020"},
            {"genre": "Pop", "release_year": "2021"},
            {"genre": "  ", "release_year": ""},
            {"genre": "", "release_year": "2020"},
        ]
        self.x, self.masks, self.columns = metadata_vectors(self.tracks)

    def test_labels_and_years(self):
        self.assertEqual(self.columns, {"genre": ["Ballad", "Pop"], "release_year": [2020, 2021]})
        np.testing.assert_allclose(self.x["genre"][0], np.ones(2) / np.sqrt(2))
        np.testing.assert_array_equal(self.masks["genre"], [True, True, False, False])
        np.testing.assert_array_equal(self.masks["release_year"], [True, True, False, True])
        self.assertEqual(self.x["release_year"][0] @ self.x["release_year"][1], 0)
        self.assertEqual(self.x["release_year"][0] @ self.x["release_year"][3], 1)

    def test_missing_values_do_not_count_as_matches(self):
        vectors = {"emotion": np.eye(4), **self.x}
        model = ContentCosine(list("ABCD"), vectors, {"emotion": np.ones(4), **self.masks})
        scores = dict(model.recommend(["A"], list(vectors)))
        self.assertAlmostEqual(scores["B"], 1 / np.sqrt(2) / 3)
        self.assertEqual(scores["C"], 0)
        self.assertEqual(scores["D"], 0.5)
        self.assertEqual(dict(model.recommend(["C"], list(self.x))), {})

    def test_tower_keeps_emotion_when_metadata_missing(self):
        emotion = np.eye(4, dtype=np.float32) * 3
        joined = tower_input(emotion, self.x)
        self.assertEqual(joined.shape, (4, 8))
        np.testing.assert_array_equal(joined[2], [0, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(np.linalg.norm(joined[0]), np.sqrt(3))
        self.assertEqual(emotion[0, 0], 3)
