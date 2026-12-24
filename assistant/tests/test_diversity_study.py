import unittest

from experiments.dialogue.diversity_study import diversify


class DiversityStudyTest(unittest.TestCase):
    def test_no_diversification_preserves_order(self):
        ids = list("abcde")
        self.assertEqual(diversify(ids, dict.fromkeys(ids, "artist"), 0, 1), ids)

    def test_window_and_cap_preserve_candidates(self):
        ids = list("abcdef")
        artists = dict(zip(ids, ("x", "x", "x", "x", "y", "z")))
        self.assertEqual(diversify(ids, artists, 3, 4), list("abcefd"))
