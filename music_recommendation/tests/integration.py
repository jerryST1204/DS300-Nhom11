"""Chạy riêng bằng python -X utf8 -B -m unittest music_recommendation.tests.integration -v."""
import json
import math
import unittest
from itertools import permutations
from urllib.parse import urlsplit

from threadpoolctl import threadpool_limits

from load_data import load_split
from music_recommendation.evaluator import evaluate_validation
from music_recommendation.final_eval import ROOT, TV2, checked_queries
from music_recommendation.recommender import MusicRecommender


class DemoIntegration(unittest.TestCase):
    def check_demo(self, model):
        # Truy vấn từng đổi hạng khi đảo thứ tự cộng các điểm M1 gần bằng nhau.
        case = ["Z9IBCWW0", "Z9IBCWIZ", "Z9O6CODZ"]
        expected = [row["track_id"] for row in model.recommend(case)]
        for order in permutations(case):
            self.assertEqual([row["track_id"] for row in model.recommend(order)], expected)
        seeds = json.loads((ROOT / "data/processed/demo_90_10.json").read_text(encoding="utf8"))[:3]
        rows = model.recommend(seeds)
        self.assertEqual(rows, model.recommend(seeds + seeds[:1]))
        shown = model.suggest(seeds, 10)
        explained = model.suggest(seeds, 10, explain=True)
        for item, detail in zip(shown, explained, strict=True):
            self.assertEqual(item, {k: detail[k] for k in item})
            self.assertTrue(detail["reason"])
            self.assertNotIn("reason", item)
        self.assertEqual(len(shown), 10)
        for row, item in zip(rows[:10], shown, strict=True):
            self.assertEqual({k: item[k] for k in row}, row)
            self.assertTrue(item["title"] and item["artist"])
            self.assertIsInstance(item["genre"], list)
            self.assertTrue(item["release_year"] is None or isinstance(item["release_year"], int))
            if item["zing_url"]:
                self.assertIn(urlsplit(item["zing_url"]).hostname, ("zingmp3.vn", "www.zingmp3.vn"))
        alias = next(t for t in model.lookup if t not in model.catalog)
        canonical = model.ids[model.lookup[alias]]
        self.assertEqual(model.recommend([alias, canonical]), model.recommend([canonical]))
        missing = next(t for t in model.tracks if t["url_basis"] != "zing" or not t["page_url"])
        self.assertIsNone(model.metadata(missing["track_id"])["zing_url"])

    def replay(self, variant, val, active, expected):
        model = MusicRecommender(metadata_variant=variant)
        self.assertTrue(model.precomputed)
        self.assertEqual(model.metadata_variant, variant)
        self.assertIn("Test" if variant is None else "Validation", model.version_label)
        self.check_demo(model)
        predictions = []

        def predict(seeds):
            rows = model.recommend(seeds)
            explained = model.suggest(seeds, 100, explain=True)
            for a, b in zip(rows, explained, strict=True):
                self.assertEqual(a, {key: b[key] for key in a})
                info = b["evidence"]
                ranks = info["source_ranks"]
                self.assertTrue(ranks and all(1 <= r <= 100 for r in ranks.values()))
                self.assertAlmostEqual(info["rrf_score"], sum(1 / (info["rrf_k"] + rank)
                                                               for rank in ranks.values()))
            self.assertEqual({r["evidence"]["rrf_rank"] for r in explained}, set(range(1, 101)))
            ids = [row["track_id"] for row in rows]
            self.assertEqual(len(set(ids)), 100)
            self.assertTrue(set(ids).isdisjoint(seeds))
            self.assertEqual([r["rank"] for r in rows], list(range(1, 101)))
            self.assertTrue(all(math.isfinite(r["score"]) for r in rows))
            predictions.append(ids)
            return [(r["track_id"], r["score"]) for r in rows]

        metrics = evaluate_validation(predict, val, model.ids)
        for key, value in metrics.items():
            if key != "mean_latency_ms":
                self.assertAlmostEqual(value, expected[key], places=9, msg=key)
        counts, top_hits, cold_hits = [], [], 0
        for q, ids in zip(val, predictions, strict=True):
            targets = set(q["target_ids"])
            found = targets.intersection(ids)
            counts.append(len(found))
            top_hits.append(bool(targets.intersection(ids[:10])))
            cold_hits += sum(model.lookup[t] not in active for t in found)
        print(model.version_label, metrics["recall@100"], sum(top_hits), cold_hits, flush=True)
        return counts, top_hits, cold_hits

    def test_full_validation(self):
        matrices, mapping, queries = load_split()
        val = checked_queries(mapping, queries, "val")
        active = set(matrices["train"].indices)
        folder = TV2 / "results/metadata"
        metrics = json.loads((folder / "validation.json").read_text(encoding="utf8"))["metrics"]
        with threadpool_limits(limits=1, user_api="blas"):
            old, hits, cold = self.replay(None, val, active, metrics["m6"])
            new, more, extra = self.replay("m4", val, active, metrics["m6+m4"])
        # Cùng mẫu số theo từng playlist nên chỉ cần so số đáp án tìm lại được.
        changes = [(b > a) - (b < a) for a, b in zip(old, new, strict=True)]
        self.assertEqual([changes.count(i) for i in (1, 0, -1)], [83, 223, 35])
        self.assertEqual((cold, extra), (1039, 1061))
        self.assertEqual(sum(b and not a for a, b in zip(hits, more)), 18)
        self.assertEqual(sum(a and not b for a, b in zip(hits, more)), 12)
