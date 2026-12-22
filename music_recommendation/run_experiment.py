"""Chạy từ thư mục dự án bằng python -B -m music_recommendation.run_experiment."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path

from load_data import load_catalog, load_split
from music_recommendation.evaluator import evaluate_validation
from music_recommendation.models.popularity import MostPopular
from music_recommendation.final_eval import CHECKPOINT, checked_queries, digest
from music_recommendation.runtime import runtime_info
from music_recommendation.verify import validation_source


def run_knn(validation, track_ids):
    from music_recommendation.models.item_knn import ItemKNN

    warm, _, queries = load_split("warm")
    warm_val = [q for q in queries if q["split"] == "val"]
    model = ItemKNN(warm["train"], track_ids)
    trials = {}
    for k in (50, 100, 200):
        recommend = partial(model.recommend, k=k)
        trials[k] = evaluate_validation(recommend, validation, track_ids)
    best = max(trials, key=lambda k: trials[k]["recall@100"])
    return {
        "model": "M1 Item-KNN",
        "train": "Warm",
        "ranking": "sum of top k positive cosine neighbors per seed, then song_id ascending",
        "warm_validation_coverage": {
            "queries_retained": len(warm_val),
            "queries_full": len(validation),
            "targets_retained": sum(len(q["target_ids"]) for q in warm_val),
            "targets_full": sum(len(q["target_ids"]) for q in validation),
            "full_queries_without_neighbors": sum(
                not model.recommend(q["seed_ids"], best) for q in validation
            ),
        },
        "selection": "highest Full validation recall@100, smaller k on tie",
        "trials": trials,
        "best_k": best,
        "metrics": trials[best],
    }


def run_als(validation, track_ids):
    from threadpoolctl import threadpool_limits
    from music_recommendation.models.als import ImplicitALS

    warm, _, queries = load_split("warm")
    train = warm["train"]
    warm_val = [q for q in queries if q["split"] == "val"]
    active = {track_ids[i] for i in train.indices}
    settings = dict(alpha=40, regularization=0.1, iterations=10, seed=42)
    trials = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for factors in (32, 64):
            model = ImplicitALS(train, track_ids, factors=factors, **settings)
            trials[factors] = evaluate_validation(model.recommend, validation, track_ids)
    best = max(trials, key=lambda f: trials[f]["recall@100"])
    return {
        "model": "M2 Implicit ALS",
        "train": "Warm",
        "ranking": "seed-only profile dot product with active songs, then song_id ascending",
        "settings": settings,
        "blas_threads": 1,
        "warm_validation_coverage": {
            "queries_retained": len(warm_val),
            "queries_full": len(validation),
            "targets_retained": sum(len(q["target_ids"]) for q in warm_val),
            "targets_full": sum(len(q["target_ids"]) for q in validation),
            "full_queries_without_active_seeds": sum(
                active.isdisjoint(q["seed_ids"]) for q in validation
            ),
        },
        "selection": "highest Full validation recall@100, fewer factors on tie",
        "trials": trials,
        "best_factors": best,
        "metrics": trials[best],
    }


def run_content(validation, track_ids, vectors, masks):
    from threadpoolctl import threadpool_limits
    from music_recommendation.models.content_cosine import ContentCosine

    model = ContentCosine(track_ids, vectors, masks)
    features = list(model.features)
    coverage = {}
    for name, (_, valid) in model.features.items():
        coverage[name] = {
            "usable_tracks": int(valid.sum()),
            "queries_without_feature": sum(
                not any(valid[model.index[t]] for t in q["seed_ids"]) for q in validation
            ),
        }
    configs = {"all": features}
    for omitted in features:
        configs[f"without_{omitted}"] = [f for f in features if f != omitted]
    trials = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for label, names in configs.items():
            recommend = partial(model.recommend, features=names)
            trials[label] = evaluate_validation(recommend, validation, track_ids)
    best = max(trials, key=lambda key: trials[key]["recall@100"])
    return {
        "model": "M3 Content Cosine",
        "ranking": "mean cosine over available seeds per feature, then mean over shared features, ties by song_id",
        "blas_threads": 1,
        "coverage": coverage,
        "selection": "highest Full validation recall@100, first configuration on tie",
        "trials": trials,
        "best_config": best,
        "best_features": configs[best],
        "metrics": trials[best],
    }


def run_two_tower(train, validation, track_ids, vectors, masks, root):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from music_recommendation.models.two_tower import TwoTower

    settings = dict(batch_size=256, learning_rate=0.001, temperature=0.1)
    init = dict(dimensions=64, seed=42)
    model = TwoTower(track_ids, vectors["emotion"], masks["emotion"], **init)
    trials, losses = {}, []
    best = None
    max_epochs, patience = 15, 3
    with threadpool_limits(limits=2, user_api="blas"):
        for epoch in range(1, max_epochs + 1):
            loss, pairs = model.fit_epoch(train, **settings)
            if not np.isfinite(loss):
                raise ValueError("Non-finite training loss")
            losses.append(loss)
            with threadpool_limits(limits=1, user_api="blas"):
                trials[epoch] = evaluate_validation(model.recommend, validation, track_ids)
            recall = trials[epoch]["recall@100"]
            print(f"Epoch {epoch}: loss={loss:.5f}, recall@100={recall:.5f}", flush=True)
            if best is None or recall > trials[best]["recall@100"]:
                best = epoch
                weights = model.weights.copy()
            elif epoch - best >= patience:
                break
    checkpoint = f"exports/m4_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.npz"
    (root / "exports").mkdir(exist_ok=True)
    np.savez(root / checkpoint, weights=weights, epoch=best, track_ids=track_ids)
    return {
        "model": "M4 Two-Tower", "train": "Full", "feature": "emotion",
        "settings": {**settings, **init}, "pairs_per_epoch": pairs,
        "max_epochs": max_epochs, "patience": patience,
        "loss": losses, "checkpoint": checkpoint, "checkpoint_sha256": digest(root / checkpoint),
        "blas_threads_inference": 1,
        "selection": "highest Full validation recall@100, earlier epoch on tie",
        "trials": trials, "best_epoch": best, "metrics": trials[best],
    }


def run_rrf(validation, track_ids, vectors, masks, root):
    from threadpoolctl import threadpool_limits
    from music_recommendation.models.hybrid_rrf import build_hybrid

    if any(set(q["seed_ids"]) != set(q["excluded_ids"]) for q in validation):
        raise ValueError("Expected Full V6 exclusions to match seed IDs")
    trials = {}
    with threadpool_limits(limits=1, user_api="blas"):
        model, config = build_hybrid(root, track_ids, vectors, masks)
        for k in (10, 30, 60):
            recommend = partial(model.recommend, k=k)
            trials[k] = evaluate_validation(recommend, validation, track_ids)
    best = max(trials, key=lambda k: trials[k]["recall@100"])
    return {
        "model": "M5 Hybrid RRF", "sources": config, "blas_threads": 1,
        "ranking": "sum 1/(k+rank) over top 100 per source after exclusions, ties by song_id",
        "selection": "highest Full validation recall@100, smaller k on tie",
        "trials": trials, "best_k": best, "metrics": trials[best],
    }


def run_mmr(validation, track_ids, vectors, masks, root):
    from threadpoolctl import threadpool_limits
    from music_recommendation.models.hybrid_rrf import build_hybrid
    from music_recommendation.models.mmr import MMR

    m5 = json.loads((root / "music_recommendation/results/validation/m5_validation.json").read_text(encoding="utf-8"))
    if m5["split"] != "val" or any(set(q["seed_ids"]) != set(q["excluded_ids"]) for q in validation):
        raise ValueError("Expected Full V6 validation and M5 validation settings")
    trials = {}
    with threadpool_limits(limits=1, user_api="blas"):
        hybrid, config = build_hybrid(root, track_ids, vectors, masks)
        if config != m5["sources"]:
            raise ValueError("M5 sources changed. Re-run M5 validation first.")
        mmr = MMR(track_ids, vectors["emotion"], masks["emotion"])

        def recommend(seeds, weight):
            candidates = hybrid.recommend(seeds, m5["best_k"])
            return mmr.rerank(candidates, weight)

        for weight in (1.0, 0.9, 0.75, 0.5, 0.25):
            metrics = evaluate_validation(partial(recommend, weight=weight), validation,
                                          track_ids, diversity=mmr.diversity_at_10)
            for key, value in m5["metrics"].items():
                if key == "mean_latency_ms":
                    continue
                if weight == 1 or key in ("recall@100", "unique_tracks@100"):
                    if metrics[key] != value:
                        raise ValueError(f"M5 consistency check failed: {key}")
            trials[weight] = metrics
            print(f"lambda={weight}: NDCG@10={metrics['ndcg@10']:.5f}, ILD@10={metrics['ild@10']:.5f}", flush=True)

    improved = [w for w in trials if trials[w]["ild@10"] > trials[1.0]["ild@10"]]
    best = max(improved, key=lambda w: trials[w]["ndcg@10"], default=1.0)
    return {
        "model": "M6 MMR", "sources": config, "rrf_k": m5["best_k"], "blas_threads": 1,
        "ranking": "MMR on M5 top 100, min-max RRF relevance, max Emotion cosine redundancy",
        "diversity": "mean pairwise 1 - Emotion cosine in top 10, macro over queries",
        "baseline_lambda": 1.0, "trials": trials,
        "selection": "provisional: highest NDCG@10 among ILD@10 improvements at fixed Recall@100, otherwise M5",
        "proposed_lambda": best, "metrics": trials[best],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["m0", "m1", "m2", "m3", "m4", "m5", "m6"], default="m0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = validation_source()
    matrices, playlist_ids, queries = load_split()
    validation = checked_queries(playlist_ids, queries, "val")

    tracks, vectors, masks = load_catalog()
    track_ids = [row["track_id"] for row in tracks]
    report = {
        **source,
        "runtime": runtime_info(),
        "dataset": "V6 Full",
        "split": "val",
        "latency_scope": "recommend through filtered ranked top 100, excluding fit and metrics",
    }
    if args.model == "m6":
        report.update(run_mmr(validation, track_ids, vectors, masks, root))
    elif args.model == "m5":
        report.update(run_rrf(validation, track_ids, vectors, masks, root))
    elif args.model == "m4":
        report.update(run_two_tower(matrices["train"], validation, track_ids, vectors, masks, root))
    elif args.model == "m3":
        report.update(run_content(validation, track_ids, vectors, masks))
    elif args.model == "m2":
        report.update(run_als(validation, track_ids))
    elif args.model == "m1":
        report.update(run_knn(validation, track_ids))
    else:
        model = MostPopular(matrices["train"], track_ids)
        report.update({
            "model": "M0 Most Popular",
            "ranking": "train playlist count descending (unseen = 0), then song_id ascending",
            "metrics": evaluate_validation(model.recommend, validation, track_ids),
        })
    if args.model in ("m5", "m6"):
        report["m4_checkpoint_sha256"] = digest(CHECKPOINT)
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    folder = root / "exports/validation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.model}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(output + "\n")
    print(path)


if __name__ == "__main__":
    main()
