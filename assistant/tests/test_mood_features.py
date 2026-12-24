import unittest

from assistant.mood_features import predictions
from assistant.catalog_retrieval import preference


class TestMoodFeatures(unittest.TestCase):
    def test_frozen_predictions(self):
        data = predictions()
        self.assertEqual(len(data), 12728)
        self.assertTrue(all(len(v) == len(set(v)) == 2 for v in data.values()))

    def test_predicted_preference_and_exclusion(self):
        row = dict(artists=set(), genres=set(), language=set(), year=0,
                   mood=None, predicted_moods=("sad", "nostalgic"))
        state = dict(soft_preferences=dict(mood=["sad"], exclude_mood=["happy"]))
        score, evidence = preference(row, state)
        self.assertEqual(score, 1)
        self.assertEqual(evidence["mood_predicted"], 1)
        self.assertEqual(evidence["avoid_mood_predicted"], 1)
