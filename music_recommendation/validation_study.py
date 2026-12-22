"""Bỏ từng nguồn RRF và phân tích theo số seed chưa gặp trong Full Train."""
from datetime import datetime, timezone
import json
import math
import subprocess
import sys

from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from music_recommendation.evaluator import evaluate_validation, recall_at_k, top_100
from music_recommendation.final_eval import ROOT, TV2, build_models, checked_queries, write_once
from music_recommendation.metadata_validation import metadata_sources
from music_recommendation.models.hybrid_rrf import HybridRRF
from music_recommendation.models.mmr import MMR
from music_recommendation.runtime import runtime_info
from music_recommendation.verify import frozen_settings, validation_source


def cold_groups(queries, seen):
    groups = {i: [] for i in range(4)}
    for q in queries:
        if q["split"] != "val" or len(q["seed_ids"]) != 3:
            raise ValueError("Expected three Validation seeds")
        groups[sum(t not in seen for t in q["seed_ids"])].append(q)
    return groups


def study(queries, ids, seen, models, hybrid, mmr, k, weight, expected, *, recalls=None):
    # Tính một lần cho mỗi bộ seed. Không dùng đáp án để tạo danh sách.
    predictions = {n: {} for n in ("m1", "m2", "m3", "m4", "m5", "m6")}
    removed = {n: {} for n in ("m1", "m2", "m3", "m4")}
    for q in queries:
        seeds = q["seed_ids"]
        key = tuple(seeds)
        lists = {}
        for name in removed:
            rows = top_100(models[name](seeds), seeds, hybrid.index)
            lists[name] = rows
            predictions[name][key] = [(r["track_id"], r["score"]) for r in rows]
        full = hybrid.fuse(lists.values(), k)
        predictions["m5"][key] = full
        predictions["m6"][key] = mmr.rerank(full, weight)
        for name in removed:
            removed[name][key] = hybrid.fuse([v for n, v in lists.items() if n != name], k)

    def score(cache, subset):
        result = evaluate_validation(lambda seeds: cache[tuple(seeds)], subset, ids)
        del result["mean_latency_ms"]  # Tra lại danh sách không đo được tốc độ mô hình.
        result["empty"] = sum(not cache[tuple(q["seed_ids"])] for q in subset)
        return result

    baseline = {n: score(cache, queries) for n, cache in predictions.items()}
    if recalls is not None:
        for q in queries:
            ranked = predictions["m6"][tuple(q["seed_ids"])]
            recalls[q["playlist_id"]] = recall_at_k([t for t, _ in ranked], q["target_ids"], 100)
    for name, row in baseline.items():
        for metric, value in row.items():
            if metric != "empty" and not math.isclose(value, expected[name][metric], abs_tol=1e-10):
                raise ValueError(f"Replay mismatch: {name} {metric}")
    groups = {}
    for count, subset in cold_groups(queries, seen).items():
        groups[count] = {"queries": len(subset),
                         "models": {n: score(cache, subset) for n, cache in predictions.items()}
                         if subset else {}}
    return {"full": baseline, "without": {n: score(c, queries) for n, c in removed.items()},
            "cold_seed_groups": groups}


def main():
    subprocess.run([sys.executable, "-B", "scripts/validate.py"], cwd=ROOT, check=True)
    settings = frozen_settings()
    matrices, mapping, queries = load_split()
    val = checked_queries(mapping, queries, "val")
    tracks, vectors, masks = load_catalog()
    ids = [t["track_id"] for t in tracks]
    seen = {ids[i] for i in matrices["train"].indices}
    k, weight = settings["m5"]["best_k"], settings["m6"]["lambda"]
    result = {**validation_source(), "runtime": runtime_info(), "split": "val",
              "dataset": "V6 Full", "rrf_k": k, "lambda": weight}
    expected = {}
    for i in range(1, 7):
        path = TV2 / "results/validation" / f"m{i}_validation.json"
        expected[f"m{i}"] = json.loads(path.read_text(encoding="utf8"))["metrics"]
    with threadpool_limits(limits=1, user_api="blas"):
        models, _ = build_models(settings, matrices["train"], ids, vectors, masks)
        mmr = MMR(ids, vectors["emotion"], masks["emotion"])
        hybrid = HybridRRF(ids, [models[f"m{i}"] for i in range(1, 5)])
        result["original"] = study(val, ids, seen, models, hybrid, mmr, k, weight, expected)
        hybrid, report = metadata_sources("m4", models, tracks, vectors, masks)
        models["m4"] = hybrid.recommenders[3]
        metrics = report["metrics"]
        expected.update(m4=metrics["m4+genre+release_year"], m5=metrics["m5+m4"], m6=metrics["m6+m4"])
        result["metadata_m4"] = study(val, ids, seen, models, hybrid, mmr, k, weight, expected)
    folder = ROOT / "exports/studies"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("validation_%Y%m%dT%H%M%S%fZ.json")
    write_once(path, result)
    print(path)


if __name__ == "__main__":
    main()
