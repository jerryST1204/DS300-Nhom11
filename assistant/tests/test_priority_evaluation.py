import unittest

from experiments.dialogue.listener_study import ndcg
from assistant.nlu import MusicNLU


class PriorityEvaluationTests(unittest.TestCase):
    def test_listener_ndcg(self):
        ratings = {"a": 3, "b": 1, "c": 0}
        self.assertAlmostEqual(ndcg(["a", "b", "c"], ratings), 1)
        self.assertLess(ndcg(["c", "b", "a"], ratings), 1)
        self.assertEqual(ndcg(["a"], {"a": 0}), 0)

    def test_context_phrases(self):
        nlu = MusicNLU()
        for text, label in (("Nhạc lúc ngồi lập trình", "work"),
                            ("Nhạc lúc tập tạ", "exercise"),
                            ("Nhạc cho lễ thành hôn", "wedding")):
            self.assertIn(label, nlu.parse(text)["soft_preferences"]["context"])
