import unittest

from experiments.dialogue.situnes_overlap import audit


class SiTunesOverlapTest(unittest.TestCase):
    def test_unique_normalized_matches_and_ambiguous_tracks(self):
        catalog = [dict(title="Bước Qua Nhau", artist="Vũ.", track_id="a"),
                   dict(title="Trùng", artist="A", track_id="b"),
                   dict(title="Trùng", artist="A", track_id="c")]
        metadata = [dict(i_id_c="1.0", music="Buoc Qua Nhau", singer="Vu"),
                    dict(i_id_c="2", music="Trùng", singer="A")]
        stage = [dict(item_id="1", user_id="u", rating="3"),
                 dict(item_id="2", user_id="u", rating="4")]
        result = audit(metadata, [stage], catalog)
        self.assertEqual(result["unique_matched_items"], 1)
        self.assertEqual(result["stages"]["1"]["matched_ratings"], 1)
