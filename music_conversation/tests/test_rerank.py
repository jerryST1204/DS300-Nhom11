import unittest
from music_conversation.rerank import rerank


class TestRerank(unittest.TestCase):
    def setUp(self):
        self.pool = [dict(title=t, artist="X", genre=[], release_year=None) for t in "AB"]
        self.state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])

    def test_order(self):
        self.assertEqual(rerank(self.pool, self.state, lambda *_: "[2,1]"), (self.pool[::-1], None))

    def test_fail_closed(self):
        for raw, reason in [("not json", "invalid_json"), ("[2,3]", "unknown_id"),
                            ("[2,2]", "duplicate_id"), ("[1]", "missing_id"),
                            ("[true,2]", "invalid_schema"), ("{}", "invalid_schema")]:
            self.assertEqual(rerank(self.pool, self.state, lambda *_: raw), (self.pool, reason))
        for error, reason in [(TimeoutError, "timeout"), (ConnectionError, "connection")]:
            def fail(*_):
                raise error
            self.assertEqual(rerank(self.pool, self.state, fail), (self.pool, reason))
