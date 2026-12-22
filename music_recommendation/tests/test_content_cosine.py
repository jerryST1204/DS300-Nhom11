import unittest

import numpy as np

from music_recommendation.models.content_cosine import ContentCosine


class ContentTests(unittest.TestCase):
    def setUp(self):
        vectors = {
            "emotion": np.array([[2, 0], [0, 3], [1, 0], [-1, 0], [0, 0]]),
            "audio": np.array([[1], [9], [-2], [8], [0]]),
        }
        masks = {"emotion": [1, 1, 1, 1, 1], "audio": [1, 0, 1, 0, 0]}
        self.model = ContentCosine(list("ABCDE"), vectors, masks)

    def test_missing_feature_and_seed_average(self):
        scores = dict(self.model.recommend(["A", "B"], ["emotion", "audio"]))
        self.assertAlmostEqual(scores["C"], (0.5 - 1) / 2)
        self.assertAlmostEqual(scores["D"], -0.5)
        self.assertNotIn("E", scores)

    def test_no_shared_feature(self):
        self.assertEqual(list(self.model.recommend(["B"], ["audio"])), [])
        self.assertEqual(list(self.model.recommend([], ["emotion"])), [])

    def test_independent_spaces_and_ties(self):
        scores = list(self.model.recommend(["A"], ["emotion"]))
        self.assertEqual(scores, [("A", 1), ("C", 1), ("B", 0), ("D", -1)])
