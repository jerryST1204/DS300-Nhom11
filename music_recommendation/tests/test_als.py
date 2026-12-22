import unittest

import numpy as np
from scipy.sparse import csr_matrix

from music_recommendation.models.als import ImplicitALS, solve_profile
from music_recommendation.evaluator import top_100


class ALSTests(unittest.TestCase):
    def setUp(self):
        train = csr_matrix([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]])
        self.ids = list("ABCD")
        self.model = ImplicitALS(train, self.ids, 2, 5, 10, 0.1, 42)

    def test_weighted_solution(self):
        # Đối chiếu với bài toán bình phương tối thiểu viết trực tiếp.
        songs = np.array([[1., 2.], [3., 1.], [0., 1.]])
        weights = np.sqrt([11, 1, 11])
        design = np.vstack([songs * weights[:, None], np.eye(2)])
        expected = np.linalg.lstsq(design, [weights[0], 0, weights[2], 0, 0], rcond=None)[0]
        actual = solve_profile(songs.T @ songs + np.eye(2), songs[[0, 2]], 10)
        np.testing.assert_allclose(actual, expected)

    def test_cold_seeds(self):
        self.assertEqual(list(self.model.recommend(["D"])), [])
        self.assertEqual(list(self.model.recommend(["D", "A"])), list(self.model.recommend(["A"])))

    def test_new_playlist(self):
        results = top_100(self.model.recommend(["A"]), ["A"], set(self.ids))
        self.assertEqual([r["track_id"] for r in results], ["B", "C"])
