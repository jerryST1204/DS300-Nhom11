import unittest
from itertools import permutations

from scipy.sparse import csr_matrix

from music_recommendation.models.item_knn import ItemKNN


class ItemKNNTests(unittest.TestCase):
    def setUp(self):
        # A, B cùng có trong P1. A, C cùng có trong P2. D chưa xuất hiện.
        train = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0]])
        self.model = ItemKNN(train, list("ABCD"))

    def test_cosine_and_tie(self):
        rows = self.model.recommend(["A"], 1)
        self.assertEqual([t for t, _ in rows], ["B"])
        self.assertAlmostEqual(rows[0][1], 1 / 2**0.5)

    def test_add_scores(self):
        rows = self.model.recommend(["B", "C"], 2)
        self.assertEqual([t for t, _ in rows], ["A"])
        self.assertAlmostEqual(rows[0][1], 2**0.5)

    def test_cold_seed(self):
        self.assertEqual(self.model.recommend(["D"], 10), [])
        self.assertEqual(self.model.recommend(["D", "B"], 10),
                         self.model.recommend(["B"], 10))

    def test_seed_permutations(self):
        # Điểm của cùng ứng viên có thể chênh một đơn vị làm tròn nếu cộng theo thứ tự nhập.
        self.model.neighbors = [([3], [x]) for x in (0.1, 0.2, 0.3)]
        results = [self.model.recommend(s, 1) for s in permutations("ABC")]
        self.assertTrue(all(rows == results[0] for rows in results))
