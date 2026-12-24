"""Comprehensive Validation-only (341 queries, 28,665 tracks) hyperparameter and weight sweeps."""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_split
from recommendation.evaluator import hit_rate_at_k, ndcg_at_k, recall_at_k, top_100
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN
from recommendation.models.two_tower import TwoTower
from recommendation.multimodal import Multimodal
from recommendation.recommender import MusicRecommender
from scripts.train_and_eval_28k import build_missing_modality_matrix


OUT = Path("reports/full_28k")


def score_lists(ranked_lists, val_targets):
    vals = [
        [ndcg_at_k(r, y, 10), recall_at_k(r, y, 100), hit_rate_at_k(r, y, 10)]
        for r, y in zip(ranked_lists, val_targets)
    ]
    return dict(zip(("ndcg10", "recall100", "hit10"), np.mean(vals, axis=0).tolist()))


def weighted_rrf(lists, weights, k=10):
    scores = defaultdict(float)
    for lst, w in zip(lists, weights):
        for r in lst:
            scores[r["track_id"]] += w / (k + r["rank"])
    order = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return order[:100]


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    old = MusicRecommender(legacy=True)
    mm = Multimodal(old, subset=False)
    ids = old.ids
    allowed = set(ids)
    ix = np.arange(len(ids), dtype=int)
    train_full = load_split()[0]["train"]
    train_warm = load_split("warm")[0]["train"]
    val_qs = [q for q in load_split()[2] if q["split"] == "val"]
    val_seeds = [q["seed_ids"] for q in val_qs]
    val_targets = [set(q["target_ids"]) for q in val_qs]
    print(f"Loaded 28k catalog ({len(ids)} tracks), val={len(val_qs)} queries", flush=True)

    # 1. Item-KNN sweep
    print("\n=== 1. Item-KNN sweep ===", flush=True)
    knn_model = ItemKNN(train_warm, ids)
    knn_results = []
    knn_cache = {}
    for k in (50, 100, 200, 400):
        rows_list = [top_100(knn_model.recommend(s, k), s, allowed) for s in val_seeds]
        m = score_lists([[r["track_id"] for r in rows] for rows in rows_list], val_targets)
        knn_results.append({"k": k, "val": m})
        knn_cache[k] = rows_list
        print(f"  k={k:>3}: NDCG@10={m['ndcg10']:.4f} R@100={m['recall100']:.4f} Hit@10={m['hit10']:.4f}", flush=True)

    # 2. Implicit ALS sweep
    print("\n=== 2. Implicit ALS sweep ===", flush=True)
    als_results = []
    als_default_rows = None
    for factors, alpha in ((32, 20), (32, 40), (64, 20), (64, 40), (64, 80)):
        t_a = time.perf_counter()
        als_model = ImplicitALS(train_warm, ids, factors=factors, iterations=10,
                                alpha=alpha, regularization=0.1, seed=42)
        rows_list = [top_100(als_model.recommend(s), s, allowed) for s in val_seeds]
        m = score_lists([[r["track_id"] for r in rows] for rows in rows_list], val_targets)
        als_results.append({"factors": factors, "alpha": alpha, "val": m,
                            "seconds": round(time.perf_counter() - t_a, 1)})
        if (factors, alpha) == (64, 40):
            als_default_rows = rows_list
        print(f"  f={factors:>3} alpha={alpha:>2}: NDCG@10={m['ndcg10']:.4f} R@100={m['recall100']:.4f} Hit@10={m['hit10']:.4f} ({time.perf_counter()-t_a:.1f}s)", flush=True)

    # Precompute similarities & default Two-Tower (80/10/10)
    print("\nPrecomputing Content similarities and loading default Two-Tower...", flush=True)
    sim_cache = [mm.similarities(s) for s in val_seeds]
    ckpt_801010 = OUT / "tower_28k_missing_modality.npz"
    with np.load(ckpt_801010, allow_pickle=False) as saved:
        assert saved["track_ids"].tolist() == ids
        w801010 = saved["weights"]
    x_801010 = build_missing_modality_matrix(mm.features, ix, (0.8, 0.1, 0.1), 0.1)
    tw_default = TwoTower(ids, x_801010, np.ones(len(ids), bool), dimensions=w801010.shape[-1])
    tw_default.weights = w801010
    tw_default.prepare_items()
    tw_default_rows = [top_100(tw_default.recommend(s), s, allowed) for s in val_seeds]
    kn_default_rows = knn_cache[200]

    # 3. Content Cosine sweep
    print("\n=== 3. Content Cosine sweep ===", flush=True)
    content_results = []
    content_default_rows = None
    for lyrics_w, audio_w in (
        (0.0, 0.0), (0.05, 0.0), (0.0, 0.05), (0.05, 0.05),
        (0.10, 0.05), (0.05, 0.10), (0.10, 0.10), (0.15, 0.15),
    ):
        co_rows = [mm.content(s, sim, lyrics_w, audio_w) for s, sim in zip(val_seeds, sim_cache)]
        standalone = score_lists([[r["track_id"] for r in rows] for rows in co_rows], val_targets)
        pipe_ranks = [
            [t for t, _ in mm.mmr.rerank(weighted_rrf([kn_default_rows[i], als_default_rows[i], co_rows[i], tw_default_rows[i]], [1, 1, 1, 1], 10), 0.9)]
            for i in range(len(val_qs))
        ]
        pipeline = score_lists(pipe_ranks, val_targets)
        content_results.append({
            "lyrics_weight": lyrics_w, "audio_weight": audio_w,
            "standalone_val": standalone, "pipeline_val": pipeline,
        })
        if (lyrics_w, audio_w) == (0.05, 0.05):
            content_default_rows = co_rows
        print(f"  L={lyrics_w:.2f} A={audio_w:.2f}: standalone N@10={standalone['ndcg10']:.4f} R@100={standalone['recall100']:.4f} | pipe N@10={pipeline['ndcg10']:.4f} R@100={pipeline['recall100']:.4f}", flush=True)

    # 4. Two-Tower 7-weight sweep (seed=42, epochs=5)
    print("\n=== 4. Two-Tower 7-weight sweep ===", flush=True)
    tt_configs = [
        ((1.0, 0.0, 0.0), 0.0),
        ((0.8, 0.1, 0.1), 0.1),
        ((0.7, 0.15, 0.15), 0.1),
        ((0.6, 0.2, 0.2), 0.1),
        ((0.6, 0.3, 0.1), 0.1),
        ((0.6, 0.1, 0.3), 0.1),
        ((0.4, 0.3, 0.3), 0.1),
    ]
    tt_results = []
    for fw, flag_scale in tt_configs:
        t_tw = time.perf_counter()
        if fw == (0.8, 0.1, 0.1):
            tw_rows = tw_default_rows
            losses = None
        else:
            x = build_missing_modality_matrix(mm.features, ix, fw, flag_scale)
            tw = TwoTower(ids, x, np.ones(len(ids), bool), dimensions=64, seed=42)
            losses = [float(tw.fit_epoch(train_full, 256, 0.001, 0.1)[0]) for _ in range(5)]
            tw_rows = [top_100(tw.recommend(s), s, allowed) for s in val_seeds]
        standalone = score_lists([[r["track_id"] for r in rows] for rows in tw_rows], val_targets)
        pipe_ranks = [
            [t for t, _ in mm.mmr.rerank(weighted_rrf([kn_default_rows[i], als_default_rows[i], content_default_rows[i], tw_rows[i]], [1, 1, 1, 1], 10), 0.9)]
            for i in range(len(val_qs))
        ]
        pipeline = score_lists(pipe_ranks, val_targets)
        tt_results.append({
            "feature_weights": list(fw), "flag_scale": flag_scale, "losses": losses,
            "standalone_val": standalone, "pipeline_val": pipeline,
        })
        print(f"  {fw}: standalone N@10={standalone['ndcg10']:.4f} R@100={standalone['recall100']:.4f} | pipe N@10={pipeline['ndcg10']:.4f} R@100={pipeline['recall100']:.4f} ({time.perf_counter()-t_tw:.1f}s)", flush=True)

    # 5. Weighted RRF sweep (k=10, MMR lambda=0.9)
    print("\n=== 5. Weighted RRF sweep ===", flush=True)
    rrf_weights = {
        "equal": [1.0, 1.0, 1.0, 1.0],
        "collab": [1.5, 1.5, 0.5, 0.5],
        "als_heavy": [1.2, 1.5, 0.7, 0.6],
        "als_tower": [1.0, 1.2, 0.8, 1.2],
        "tower_heavy": [0.8, 0.8, 1.0, 1.4],
        "content_heavy": [0.8, 0.8, 1.5, 0.9],
    }
    rrf_results = []
    fused_equal = [
        weighted_rrf([kn_default_rows[i], als_default_rows[i], content_default_rows[i], tw_default_rows[i]], [1, 1, 1, 1], 10)
        for i in range(len(val_qs))
    ]
    for name, w in rrf_weights.items():
        ranks = [
            [t for t, _ in mm.mmr.rerank(weighted_rrf([kn_default_rows[i], als_default_rows[i], content_default_rows[i], tw_default_rows[i]], w, 10), 0.9)]
            for i in range(len(val_qs))
        ]
        m = score_lists(ranks, val_targets)
        rrf_results.append({"name": name, "weights": w, "val": m})
        print(f"  {name:<14} {w}: NDCG@10={m['ndcg10']:.4f} R@100={m['recall100']:.4f} Hit@10={m['hit10']:.4f}", flush=True)

    # 6. MMR lambda sweep
    print("\n=== 6. MMR lambda sweep ===", flush=True)
    mmr_results = []
    for lam in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
        ranks = [[t for t, _ in mm.mmr.rerank(fused_equal[i], lam)] for i in range(len(val_qs))]
        m = score_lists(ranks, val_targets)
        m["ild10"] = float(np.mean([mm.mmr.diversity_at_10(r) for r in ranks]))
        mmr_results.append({"lambda": lam, "val": m})
        print(f"  lambda={lam:.2f}: NDCG@10={m['ndcg10']:.4f} R@100={m['recall100']:.4f} Hit@10={m['hit10']:.4f} ILD@10={m['ild10']:.4f}", flush=True)

    report = {
        "catalog": len(ids),
        "validation_queries": len(val_qs),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "note": "Validation-only sweeps on full 28,665 catalog. Test and Fresh were NOT touched.",
        "item_knn": knn_results,
        "implicit_als": als_results,
        "content_cosine": content_results,
        "two_tower": tt_results,
        "weighted_rrf": rrf_results,
        "mmr_lambda": mmr_results,
    }
    out_path = OUT / "full_hyperparam_sweep.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"\nSaved {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
