import unittest

from experiments.dialogue.cpcd_overlap import audit


class CPCDOverlapTest(unittest.TestCase):
    def test_only_unique_exact_matches_and_prior_likes(self):
        catalog = [dict(title="A", artist="X", track_id="1"),
                   dict(title="B", artist="Y", track_id="2"),
                   dict(title="B", artist="Y", track_id="3")]
        dialog = dict(tracks={"a": dict(track_titles="A", track_artists=["X"]),
                              "b": dict(track_titles="B", track_artists=["Y"])},
                      turns=[dict(liked_results=["a"], disliked_results=["b"]),
                             dict(liked_results=[], disliked_results=["a"])])
        result = audit([dialog], catalog)
        self.assertEqual(result["unique_zing_tracks"], 1)
        self.assertEqual(result["judged_pairs"], 1)
        self.assertEqual(result["turns_with_prior_matched_likes"], 1)
