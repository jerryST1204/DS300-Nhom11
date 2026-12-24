"""Evaluate all 7 methods (including Most Popular) on full 28,665 catalog for Validation (341) and Test (158)."""
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_split
from recommendation.evaluator import hit_rate_at_k, ndcg_at_k, recall_at_k, top_100
from recommendation.models.popularity import MostPopular
from recommendation.recommender import MusicRecommender


OUT = Path("reports/full_28k")


def eval_split(methods, mmr, queries, allowed):
    res = {}
    for name, fn in methods:
        vals = []
        ilds = []
        seen = set()
        for q in queries:
            s = q["seed_ids"]
            y = set(q["target_ids"])
            ranked = fn(s)
            seen.update(ranked)
            ilds.append(mmr.diversity_at_10(ranked))
            vals.append([
                ndcg_at_k(ranked, y, 10),
                recall_at_k(ranked, y, 100),
                hit_rate_at_k(ranked, y, 10),
            ])
        arr = np.array(vals)
        res[name] = {
            "ndcg10": float(arr[:, 0].mean()),
            "recall100": float(arr[:, 1].mean()),
            "hit10": float(arr[:, 2].mean()),
            "ild10": float(np.mean(ilds)),
            "coverage100": len(seen) / len(allowed),
        }
    return res


def main():
    t0 = time.perf_counter()
    old = MusicRecommender(legacy=True)
    new = MusicRecommender()
    assert len(new.ids) == 28665
    ids = new.ids
    allowed = set(ids)
    mmr = new.multimodal.mmr
    train_full = load_split()[0]["train"]
    pop = MostPopular(train_full, ids)

    kn_fn = new.multimodal.full[0]
    als_fn = new.multimodal.full[1]
    tw_fn = new.multimodal.full[2]
    cb_fn = new.lyric_sources[2]

    def rank_from_raw(fn):
        return lambda s: [r["track_id"] for r in top_100(fn(s), s, allowed)]

    def rank_from_pairs(fn):
        return lambda s: [t for t, _ in fn(s)]

    methods = [
        ("Most Popular", rank_from_raw(pop.recommend)),
        ("Item-KNN", rank_from_raw(kn_fn)),
        ("Implicit ALS", rank_from_raw(als_fn)),
        ("Content Cosine (50/50)", rank_from_raw(cb_fn)),
        ("Two-Tower (80/10/10)", rank_from_raw(tw_fn)),
        ("Text-Only Hybrid (V7)", rank_from_pairs(old.rank)),
        ("VieMuse 28k (RRF + MMR)", rank_from_pairs(new.rank)),
    ]

    all_qs = load_split()[2]
    val_qs = [q for q in all_qs if q["split"] == "val"]
    test_qs = [q for q in all_qs if q["split"] == "test"]

    report = {
        "catalog": len(ids),
        "validation": {"queries": len(val_qs), "methods": eval_split(methods, mmr, val_qs, allowed)},
        "test": {"queries": len(test_qs), "methods": eval_split(methods, mmr, test_qs, allowed)},
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "methods_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
