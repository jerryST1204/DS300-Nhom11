import unittest

import numpy as np
from scipy.sparse import csr_matrix

from music_recommendation.models.two_tower import TwoTower, backward, batch_loss, encode, training_pairs


class TowerTests(unittest.TestCase):
    def test_pairs(self):
        train = csr_matrix([[1, 0, 1, 0, 0], [1, 1, 1, 1, 1]])
        pairs = training_pairs(train, np.random.default_rng(42))
        self.assertEqual(sorted(map(tuple, pairs[:, :2])), list(zip(*train.nonzero())))
        for row, target, *seeds in pairs:
            seeds = [i for i in seeds if i >= 0]
            self.assertNotIn(target, seeds)
            self.assertEqual(len(set(seeds)), 1 if row == 0 else 3)
            self.assertTrue(all(train[row, i] for i in seeds))

    def test_no_false_negatives(self):
        loss, dq, di = batch_loss(np.eye(2), np.eye(2), np.ones((2, 2), bool), 0.1)
        self.assertEqual(loss, 0)
        self.assertFalse(dq.any() or di.any())

    def test_gradients(self):
        rng = np.random.default_rng(9)
        weights = rng.normal(size=(2, 3, 2))
        x = np.eye(3)

        def evaluate():
            q, i = [encode(x, w) for w in weights]
            loss, dq, di = batch_loss(q[0], i[0], np.eye(3, dtype=bool), 0.5)
            return loss, np.stack([backward(x, q, dq), backward(x, i, di)])

        _, grad = evaluate()
        for idx in np.ndindex(weights.shape):
            old = weights[idx]
            weights[idx] = old + 1e-6
            plus = evaluate()[0]
            weights[idx] = old - 1e-6
            minus = evaluate()[0]
            weights[idx] = old
            self.assertAlmostEqual(grad[idx], (plus - minus) / 2e-6, places=6)

    def test_training_and_ranking(self):
        train = csr_matrix([[1, 1, 0], [0, 1, 1]])
        model = TwoTower(list("ABC"), np.eye(3), [True] * 3, dimensions=4)
        before = model.weights.copy()
        model.fit_epoch(train, 4, 0.001, 0.1)
        self.assertTrue(all(np.any(x != y) for x, y in zip(before, model.weights)))
        self.assertEqual(set(dict(model.recommend(["A"]))), set("ABC"))
        self.assertEqual(model.recommend([]), [])
