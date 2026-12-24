import unittest

from experiments.dialogue.apple_holdout import track_items


class AppleHoldoutTest(unittest.TestCase):
    def test_only_extracts_tracks_from_selected_playlist(self):
        page = {"sections": [
            {"id": "track-lockup - pl.abc - 123", "title": "Bài hát",
             "subtitleLinks": [{"title": "Ca sĩ"}, {"title": "Khách mời"}]},
            {"id": "track-lockup - pl.other - 123", "title": "Bài khác"},
        ]}
        self.assertEqual(list(track_items(page, "pl.abc")),
                         [dict(title="Bài hát", artists=["Ca sĩ", "Khách mời"])])
