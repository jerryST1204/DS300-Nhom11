import unittest
import json
from unittest.mock import patch
from assistant.rerank import ollama, rerank


class TestRerank(unittest.TestCase):
    def test_ollama_uses_gemma(self):
        with patch("assistant.rerank.urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = b'{"response":"[2,1]"}'
            self.assertEqual(ollama("test", 2), "[2,1]")
            payload = json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["model"], "gemma3:4b")

    def setUp(self):
        self.pool = [dict(title=t, artist="X", genre=[], release_year=None) for t in "AB"]
        self.state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])

    def test_order(self):
        self.assertEqual(rerank(self.pool, self.state, lambda *_: "[2,1]"), (self.pool[::-1], None))

    def test_seed_metadata_in_prompt(self):
        seed = dict(title="Bài mẫu", artist="Vũ.", genre=["Indie"], release_year=2020)
        def generate(prompt, size):
            self.assertIn(["Bài mẫu", "Vũ.", ["Indie"], 2020], json.loads(prompt.split("\n")[-1])[0]["seed_songs"])
            return "[2,1]"
        self.assertEqual(rerank(self.pool, self.state, generate, seeds=[seed]), (self.pool[::-1], None))

    def test_fail_closed(self):
        for raw, reason in [("not json", "invalid_json"), ("[2,3]", "unknown_id"),
                            ("[2,2]", "duplicate_id"), ("[1]", "missing_id"),
                            ("[true,2]", "invalid_schema"), ("{}", "invalid_schema")]:
            self.assertEqual(rerank(self.pool, self.state, lambda *_: raw), (self.pool, reason))
        for error, reason in [(TimeoutError, "timeout"), (ConnectionError, "connection")]:
            def fail(*_):
                raise error
            self.assertEqual(rerank(self.pool, self.state, fail), (self.pool, reason))
