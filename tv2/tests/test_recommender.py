import unittest
from unittest.mock import Mock

from tv2.recommender import MusicRecommender
from tv2.verify import verify


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.model = MusicRecommender.__new__(MusicRecommender)
        self.model.ids = list("ABC")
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

    def test_evidence(self):
        verify()
