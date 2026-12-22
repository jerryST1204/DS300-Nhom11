import json
import unittest
import numpy as np

from music_recommendation.metadata_validation import tower_input
from music_recommendation.final_eval import TV2
from music_recommendation.models.hybrid_rrf import HybridRRF
from music_recommendation.recommender import explain_rank
from music_recommendation.validation_study import cold_groups


class StudyTests(unittest.TestCase):
    def test_saved_results(self):
        folder = TV2 / "results/studies"
        features = json.loads((folder / "features.json").read_text(encoding="utf8"))
        study = json.loads((folder / "validation.json").read_text(encoding="utf8"))
        self.assertEqual(features["split"], "val")
        self.assertEqual(study["split"], "val")
        self.assertEqual(features["manifest_sha256"], study["manifest_sha256"])
        self.assertEqual(set(features["variants"]), {"emotion", "genre", "release_year", "both"})
        for row in features["variants"].values():
            curve = row["recall_by_epoch"]
            self.assertEqual(curve.index(max(curve)) + 1, row["best_epoch"])
            self.assertEqual(max(curve), row["metrics"]["recall@100"])
            self.assertEqual(row["metrics"]["queries"], 341)
        for variant in ("original", "metadata_m4"):
            result = study[variant]
            self.assertEqual(set(result["without"]), {"m1", "m2", "m3", "m4"})
            self.assertTrue(all(r["queries"] == 341 for r in result["without"].values()))
            groups = result["cold_seed_groups"]
            self.assertEqual([groups[str(i)]["queries"] for i in range(4)], [210, 74, 33, 24])
            for name, baseline in result["full"].items():
                for key in ("recall@100", "recall@10", "ndcg@10", "hit_rate@10"):
                    weighted = sum(g["queries"] * g["models"][name][key] for g in groups.values())
                    self.assertAlmostEqual(weighted / 341, baseline[key])

    def test_evidence_after_exclusion(self):
        source = lambda ids: lambda seeds: [(t, 1) for t in ids]
        hybrid = HybridRRF("SABC", [source("SAAB"), source(""), source("CB"), source("A")])
        evidence = {}
        actual = hybrid.recommend(["S"], 60, evidence=evidence)
        self.assertEqual(actual, hybrid.recommend(["S"], 60))
        self.assertEqual(evidence["B"]["source_ranks"], {"m1": 2, "m3": 2})
        self.assertNotIn("S", evidence)
        self.assertEqual(evidence["A"]["rrf_rank"], 1)
        self.assertAlmostEqual(evidence["A"]["rrf_score"], 2 / 61)
        self.assertNotIn("ALS", explain_rank(evidence["B"], 2, []))
        self.assertIn("V-Pop", explain_rank(evidence["A"], 2, ["V-Pop"]))

    def test_seed_groups_do_not_use_targets(self):
        qs = [dict(split="val", seed_ids=list(s), target_ids=["Z"])
              for s in ("ABC", "ABX", "AXY", "XYZ")]
        groups = cold_groups(qs, set("ABC"))
        for i in range(4):
            self.assertEqual(groups[i], [qs[i]])
        self.assertEqual(cold_groups(qs[:1], set("ABC"))[3], [])
        with self.assertRaises(ValueError):
            cold_groups([dict(qs[0], split="test")], set("ABC"))

    def test_single_feature(self):
        extra = {"genre": np.ones((2, 3)), "release_year": np.ones((2, 1))}
        self.assertEqual(tower_input(np.eye(2), extra, ["genre"]).shape, (2, 5))
        self.assertEqual(tower_input(np.eye(2), extra, ["release_year"]).shape, (2, 3))
