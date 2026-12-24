import unittest
from unittest.mock import patch

from assistant.catalog_retrieval import diversify_artists
from assistant.lab import compare, dispatch
from assistant.nlu import MusicNLU


class ReportRoutesTests(unittest.TestCase):
    def test_web_chat_never_calls_llm(self):
        with patch("assistant.rerank.ollama", side_effect=AssertionError("LLM called")), \
                patch("assistant.context_nlu.classify", side_effect=AssertionError("NLU LLM called")):
            result = dispatch(dict(session="a" * 32, action="chat",
                                   query="Nhạc Việt để nâng tạ", llm=True, context_llm=True))
        self.assertEqual(result["reply"]["mode"], "M7")

    def test_web_rejects_experimental_comparison(self):
        with self.assertRaises(ValueError):
            dispatch(dict(session="b" * 32, action="compare",
                          seeds=["Z6ZZACB6"], models=["m8"]))

    def test_comparison_fallback_matches_m7(self):
        from assistant.lab import engine
        code = engine().model.ids[0]
        with patch("assistant.lab.models", return_value={}), \
                patch("assistant.rerank.rerank", side_effect=lambda rows, *_args, **_kwargs: (rows, "duplicate_id")):
            result = compare([code], ["m7", "m8"], 10)
        self.assertEqual(result["m8"]["fallback"], "duplicate_id")
        self.assertEqual([r["track_id"] for r in result["m7"]["rows"]],
                         [r["track_id"] for r in result["m8"]["rows"]])

    def test_chat_keeps_hybrid_experimental(self):
        with patch("assistant.lab.hybrid_engine", side_effect=AssertionError("hybrid used")):
            result = dispatch(dict(session="routecheck1234567890123456789012", action="chat",
                                   query="Gợi ý 3 bài nhạc Việt", hybrid=True, semantic=True))
        self.assertNotIn("channels", result["trace"])
        self.assertEqual(result["reply"]["mode"], "M7")

    def test_reduced_mood(self):
        parsed = MusicNLU().parse("Giống Vũ. nhưng bớt buồn")
        self.assertIn("sad", parsed["soft_preferences"].get("exclude_mood", []))
        self.assertTrue(parsed["similar_artists"])

    def test_artist_diversity_and_explicit_request(self):
        data = [dict(artist="A" if i < 5 else "B", track_id=str(i)) for i in range(8)]
        finder = type("Finder", (), dict(rows=data, lookup={str(i): i for i in range(8)}))()
        rows = [dict(track_id=str(i)) for i in range(8)]
        ranked = diversify_artists(rows, finder, {}, 5)
        self.assertEqual([r["track_id"] for r in ranked[:5]], ["0", "1", "2", "5", "6"])
        self.assertEqual(diversify_artists(rows, finder, {"hard_constraints": {"artists": ["A"]}}, 5), rows)

    def test_diversity_preserves_nearby_order(self):
        data = [dict(artist="A" if i < 5 else "B", track_id=str(i)) for i in range(8)]
        finder = type("Finder", (), dict(rows=data, lookup={str(i): i for i in range(8)}))()
        rows = [dict(track_id=str(i)) for i in range(8)]
        result = diversify_artists(rows, finder, {}, 5)
        self.assertEqual([r["track_id"] for r in result[:5]], ["0", "1", "2", "5", "6"])
        self.assertEqual({r["track_id"] for r in result}, {r["track_id"] for r in rows})
