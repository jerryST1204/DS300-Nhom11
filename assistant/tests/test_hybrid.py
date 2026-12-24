import unittest
from unittest.mock import patch
import numpy as np
from assistant.engine import MusicEngine
from assistant.semantic import document_vectors, _documents


class TestHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = MusicEngine(legacy=True, hybrid=True, adaptive=True)

    def test_real_channels_and_constraints(self):
        trace = {}
        c = self.e.session()
        c.turn("Z6ZZACB6")
        reply = self.e.reply(c, "Chỉ 3 bài nhạc Việt không rap", generate=None, trace=trace)
        self.assertEqual(reply["mode"], "hybrid")
        self.assertEqual(len(reply["items"]), 3)
        self.assertIn("m1", trace["channels"])
        for row in reply["items"]:
            data = self.e.finder.rows[self.e.finder.lookup[row["track_id"]]]
            self.assertIn("vi", data["language"])
            self.assertNotIn("rap", data["genres"])
            self.assertTrue(row["evidence"]["channel_ranks"])

    def test_semantic_failure_falls_back(self):
        state = self.e.session().turn("Z6ZZACB6")
        with patch("assistant.semantic.semantic_rank", side_effect=OSError("offline")):
            rows, channels, error = self.e.hybrid_retrieve(state, "nhạc tương tự", semantic=True)
        self.assertTrue(rows)
        self.assertEqual(error, "semantic_unavailable")
        self.assertNotIn("semantic", channels)

    def test_document_cache_reuses_overlap(self):
        _documents.clear()
        try:
            with patch("assistant.semantic.embed", side_effect=lambda x: np.ones((len(x), 2))) as embed:
                document_vectors(["a", "b"])
                document_vectors(["b", "c"])
                self.assertEqual(embed.call_count, 2)
                self.assertEqual(embed.call_args.args[0], ["c"])
        finally:
            _documents.clear()

    def test_undo_restores_previous_constraints(self):
        c = self.e.session()
        c.turn("Z6ZZACB6")
        c.turn("Chỉ tiếng Việt")
        c.turn("Không rap")
        self.assertIn("exclude_genres", c.hard)
        c.turn("Hoàn tác")
        self.assertEqual(c.hard, {"language": ["vi"]})

    def test_title_qualified_by_artist_prefix(self):
        c = self.e.session()
        # Supply a deterministic artist-prefixed title independently of catalog turnover.
        finder = self.e.finder
        i = next(i for i,r in enumerate(finder.rows) if r["artist"] == "Sơn Tùng M-TP")
        sample = dict(finder.rows[i], title="Sơn Tùng M-TP - Đừng Làm Trái Tim Anh Đau")
        with patch.object(finder, "by_title", {"son tung m tp dung lam trai tim anh dau":[i]}), patch.object(
                finder, "rows", finder.rows[:i]+[sample]+finder.rows[i+1:]):
            r = c.turn("Bài hát Đừng Làm Trái Tim Anh Đau của Sơn Tùng M-TP")
        self.assertEqual(r["status"], "ready")
        self.assertEqual(self.e.finder.rows[self.e.finder.lookup[r["seed_ids"][0]]]["artist"], "Sơn Tùng M-TP")

    def test_missing_original(self):
        with patch.object(self.e.finder, "by_title", {}):
            r = self.e.session().turn("Bài hát Đừng Làm Trái Tim Anh Đau của Sơn Tùng M-TP")
        self.assertEqual(r["status"], "clarify")
        self.assertFalse(r["seed_ids"])
        self.assertIn("nghệ sĩ", r["message"])

    def test_category_memory_and_cold_profile(self):
        from assistant.profile import Profile
        c = self.e.session()
        self.e.reply(c, "Nhạc Việt sau 2015", generate=None)
        r = self.e.reply(c, "Không nghe jazz", generate=None)
        self.assertEqual(r["hard_constraints"]["year_min"], 2016)
        self.assertEqual(r["hard_constraints"]["language"], ["vi"])
        self.assertTrue(r["items"])
        p = Profile(self.e)
        self.assertEqual(len(p.generate(count=5)), 5)

    def test_contextual_rerank_validation(self):
        from assistant.context_rerank import contextual_rerank
        c = self.e.session()
        state = c.turn("Z6ZZACB6")
        _, pool = self.e.retrieve(state)
        pool = pool[:4]
        seeds = [self.e.model.metadata(x) for x in state["seed_ids"]]
        out, error = contextual_rerank(pool, state, seeds, lambda p,n: '[4,3,2,1]')
        self.assertIsNone(error)
        self.assertEqual({r["track_id"] for r in out}, {r["track_id"] for r in pool})
        for response in ('[1,1,2,3]', '[1,2]', 'not json', '[true,2,3,4]'):
            out, error = contextual_rerank(pool, state, seeds, lambda p,n: response)
            self.assertTrue(error)
            self.assertEqual(out, pool)

    def test_incompatible_models_rejected(self):
        from assistant.rerank import MODEL
        with self.assertRaises(ValueError):
            MusicEngine(legacy=True, hybrid=True, score_model=MODEL)
        with self.assertRaises(ValueError):
            MusicEngine(legacy=True, hybrid=True, contextual=True)

    def test_skip_is_distinct_from_dislike(self):
        from assistant.profile import Profile
        p = Profile(self.e)
        code = "Z6ZZACB6"
        p.event(code, "skip")
        self.assertIn(code, p.skipped)
        self.assertNotIn(code, p.disliked)
        p.event(code, "like")
        self.assertNotIn(code, p.skipped)
        self.assertIn(code, p.liked)

    def test_hybrid_cold_start_has_metadata_channel(self):
        trace = {}
        reply = self.e.reply(self.e.session(), "Gợi ý 3 bài nhạc Việt", generate=None, trace=trace)
        self.assertEqual(reply["mode"], "hybrid")
        self.assertEqual(len(reply["items"]), 3)
        self.assertTrue(trace["channels"]["metadata"])
        self.assertTrue(all("vi" in self.e.finder.rows[self.e.finder.lookup[r["track_id"]]]["language"]
                            for r in reply["items"]))
