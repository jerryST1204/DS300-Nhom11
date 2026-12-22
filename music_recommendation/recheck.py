"""Đối chiếu các thí nghiệm bổ sung và kiểm định theo cặp trên Validation."""
from datetime import datetime, timezone
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from music_recommendation.evaluator import evaluate_validation
from music_recommendation.final_eval import ROOT, TV2, build_models, checked_queries, digest, fingerprints, write_once
from music_recommendation.metadata_validation import metadata_sources, metadata_vectors, tower_input
from music_recommendation.models.hybrid_rrf import HybridRRF
from music_recommendation.models.mmr import MMR
from music_recommendation.models.two_tower import TwoTower
from music_recommendation.precompute import load_collaborative
from music_recommendation.runtime import runtime_info
from music_recommendation.validation_study import study
from music_recommendation.verify import frozen_settings, require, validation_source

STUDIES = TV2 / "results/studies"


def paired(original, updated, seed=42, boot=20000, permutations=100000):
    """Khoảng percentile theo playlist và phép đổi dấu hai phía dưới giả thuyết hoán đổi được."""
    if not original or original.keys() != updated.keys():
        raise ValueError("Expected matching playlist IDs")
    delta = np.array([updated[k] - original[k] for k in original], dtype=float)
    if not np.isfinite(delta).all():
        raise ValueError("Invalid paired values")
    rng = np.random.default_rng(seed)
    means = np.empty(boot)
    for i in range(0, boot, 500):
        block = means[i:i + 500]
        block[:] = rng.choice(delta, size=(len(block), len(delta))).mean(axis=1)
    nonzero = delta[delta != 0]
    threshold = abs(delta.sum()) - 1e-12
    exceed = 0
    for i in range(0, permutations, 500):
        signs = 2 * rng.integers(2, size=(min(500, permutations-i), len(nonzero))) - 1
        exceed += int(np.count_nonzero(np.abs((signs * nonzero).sum(axis=1)) >= threshold))
    return {"metric": "recall@100", "queries": len(delta), "seed": seed,
            "original": float(np.mean(list(original.values()))),
            "metadata_m4": float(np.mean(list(updated.values()))),
            "delta": float(delta.mean()), "bootstrap_samples": boot,
            "percentile_95": np.quantile(means, [.025, .975]).tolist(),
            "sign_flips": permutations, "two_sided_p": (1 + exceed) / (1 + permutations),
            "wins": int(sum(delta > 0)), "ties": int(sum(delta == 0)), "losses": int(sum(delta < 0))}


def replay():
    settings = frozen_settings()
    matrices, mapping, qs = load_split()
    val = checked_queries(mapping, qs, "val")
    tracks, vectors, masks = load_catalog()
    ids = [t["track_id"] for t in tracks]
    seen = {ids[i] for i in matrices["train"].indices}
    extra, _, _ = metadata_vectors(tracks)
    features = json.loads((STUDIES / "features.json").read_text(encoding="utf8"))
    weights = json.loads((STUDIES / "weights.json").read_text(encoding="utf8"))
    previous = json.loads((STUDIES / "validation.json").read_text(encoding="utf8"))
    for field in ("genre", "release_year"):
        info = weights[field]
        path = STUDIES / info["file"]
        require(digest(path) == info["sha256"], f"Bad weights: {field}")
        ref = features["variants"][field]
        with np.load(path) as data:
            require(int(data["epoch"]) == ref["best_epoch"] == info["epoch"], field)
        x = tower_input(vectors["emotion"], extra, [field])
        tower = TwoTower.load(path, ids, x, masks["emotion"])
        actual = evaluate_validation(tower.recommend, val, ids)
        for key, expected in ref["metrics"].items():
            if key != "mean_latency_ms":
                require(abs(actual[key] - expected) < 1e-10, f"{field} {key}")
        del tower, x
    models, _ = build_models(settings, matrices["train"], ids, vectors, masks)
    cache = load_collaborative(ids, settings)
    require(cache is not None, "Missing precomputed models")
    knn, als = cache
    for q in val:
        seeds = q["seed_ids"]
        require(models["m1"](seeds) == knn.recommend(seeds[::-1], settings["m1"]["best_k"]),
                "KNN cache or seed order mismatch")
    fresh = models["m2"].__self__
    for name in ("active", "songs", "base"):
        require(np.allclose(getattr(fresh, name), getattr(als, name), atol=1e-10, rtol=1e-9),
                f"ALS cache mismatch: {name}")
    mmr = MMR(ids, vectors["emotion"], masks["emotion"])
    recalls = {"original": {}, "metadata_m4": {}}
    for name in recalls:
        if name == "original":
            hybrid = HybridRRF(ids, [models[f"m{i}"] for i in range(1, 5)])
        else:
            hybrid, _ = metadata_sources("m4", models, tracks, vectors, masks)
            models["m4"] = hybrid.recommenders[3]
        rows = study(val, ids, seen, models, hybrid, mmr, settings["m5"]["best_k"],
                     settings["m6"]["lambda"], previous[name]["full"], recalls=recalls[name])
        require(json.loads(json.dumps(rows)) == previous[name], f"Study mismatch: {name}")
    return paired(recalls["original"], recalls["metadata_m4"])


def main():
    source = validation_source()
    runtime = runtime_info()
    with threadpool_limits(limits=1, user_api="blas"):
        stats = replay()
    folder = ROOT / "exports/recheck" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    archive = folder / "source.zip"
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for name in runtime["source_sha256"]:
            z.write(ROOT / name, name)
    require(fingerprints() == runtime["source_sha256"], "Source changed during replay")
    write_once(folder / "recheck.json", {**source, "split": "val", "runtime": runtime,
               "archive_sha256": digest(archive), "paired": stats,
               "verified": ["m1_order", "warm_cache", "genre", "release_year", "hybrid", "cold"]})
    print(folder, stats)


if __name__ == "__main__":
    main()
