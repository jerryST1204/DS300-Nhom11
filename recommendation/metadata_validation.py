"""Thử Genre và năm công bố của the dataset trên Full Validation, tách khỏi Test."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.evaluator import evaluate_validation
from recommendation.final_eval import CHECKPOINT, ROOT, RECOMMENDATION, build_models, checked_queries, digest
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from recommendation.run_experiment import run_two_tower
from recommendation.runtime import runtime_info
from recommendation.verify import METADATA_SOURCE_COMMIT, frozen_settings, validation_source


def metadata_vectors(tracks):
    """Mỗi nhãn hoặc năm có một cột. Ô thiếu có mask False."""
    genres = [{g.strip() for g in t["genre"].split("|") if g.strip()} for t in tracks]
    years = [{int(t["release_year"])} if t["release_year"].strip() else set()
             for t in tracks]
    vectors, masks, columns = {}, {}, {}
    for name, rows in (("genre", genres), ("release_year", years)):
        columns[name] = sorted(set().union(*rows))
        index = {value: i for i, value in enumerate(columns[name])}
        x = np.zeros((len(rows), len(index)), dtype=np.float32)
        for i, labels in enumerate(rows):
            for label in labels:
                x[i, index[label]] = 1 / np.sqrt(len(labels))
        vectors[name] = x
        masks[name] = x.any(axis=1)
    return vectors, masks, columns


def tower_input(emotion, extra, fields=("genre", "release_year")):
    # Mỗi khối có độ dài 1 nếu có dữ liệu. M4 chuẩn hóa lại sau khi ghép.
    norms = np.linalg.norm(emotion, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid Emotion vector")
    return np.concatenate([emotion / norms, *(extra[k] for k in fields)], axis=1)


def metadata_sources(variant, models, tracks, vectors, masks):
    """Nạp bản thử nghiệm độc lập, không ghi vào hồ sơ Test."""
    if variant not in ("m3", "m4", "both"):
        raise ValueError("Expected metadata_variant='m3', 'm4' or 'both'")
    folder = RECOMMENDATION / "results/metadata"
    report = json.loads((folder / "validation.json").read_text(encoding="utf8"))
    ids = [t["track_id"] for t in tracks]
    extra, valid, columns = metadata_vectors(tracks)
    if (report["split"] != "val" or report["columns"] != columns
            or digest(ROOT / "data/manifest.json") != report["manifest_sha256"]):
        raise ValueError("Metadata version mismatch")
    m3, m4 = models["m3"], models["m4"]
    if variant in ("m3", "both"):
        content = ContentCosine(ids, {**vectors, **extra}, {**masks, **valid})
        m3 = partial(content.recommend, features=report["m3_base"] + ["genre", "release_year"])
    if variant in ("m4", "both"):
        training = report["m4_training"]
        checkpoint = folder / training["checkpoint"]
        if digest(checkpoint) != training["checkpoint_sha256"]:
            raise ValueError("Metadata M4 checkpoint mismatch")
        x = tower_input(vectors["emotion"], extra)
        m4 = TwoTower.load(checkpoint, ids, x, masks["emotion"]).recommend
    hybrid = HybridRRF(ids, [models["m1"], models["m2"], m3, m4])
    return hybrid, report


def metadata_ranker(variant, models, tracks, vectors, masks):
    hybrid, report = metadata_sources(variant, models, tracks, vectors, masks)
    ids = [t["track_id"] for t in tracks]
    mmr = MMR(ids, vectors["emotion"], masks["emotion"])

    def rerank(seeds, *, evidence=None):
        candidates = hybrid.recommend(seeds, report["rrf_k"], evidence=evidence)
        return mmr.rerank(candidates, report["lambda"])

    return rerank


def main():
    subprocess.run([sys.executable, "-B", "scripts/validate.py"], cwd=ROOT, check=True)
    source = validation_source()
    if source["data_commit"] != METADATA_SOURCE_COMMIT:
        raise ValueError("Expected the dataset metadata from 27a0b04")
    settings = frozen_settings()
    source.update(runtime=runtime_info(), baseline_m4_sha256=digest(CHECKPOINT))
    matrices, mapping, queries = load_split()
    val = checked_queries(mapping, queries, "val")
    tracks, vectors, masks = load_catalog()
    ids = [t["track_id"] for t in tracks]
    extra, valid, columns = metadata_vectors(tracks)
    folder = ROOT / "exports/metadata" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    x = tower_input(vectors["emotion"], extra)
    training = run_two_tower(matrices["train"], val, ids, {"emotion": x}, masks, folder)
    training["feature"] = ["emotion", "genre", "release_year"]
    checkpoint = folder / training["checkpoint"]
    tower = TwoTower.load(checkpoint, ids, x, masks["emotion"])
    del x
    results = {}
    report = {**source, "split": "val", "dataset": "V6 Full", "columns": columns,
              "coverage": {k: int(v.sum()) for k, v in valid.items()},
              "m4_training": training, "metrics": results,
              "rrf_k": settings["m5"]["best_k"], "lambda": settings["m6"]["lambda"],
              "m3_base": settings["m3"]["best_features"]}

    def score(label, fn, diversity=None):
        row = evaluate_validation(fn, val, ids, diversity=diversity)
        results[label] = row
        print(label, row["recall@100"], row["ndcg@10"], flush=True)
        return row

    with threadpool_limits(limits=1, user_api="blas"):
        models, diversity = build_models(settings, matrices["train"], ids, vectors, masks)
        for name in ("m3", "m4", "m5", "m6"):
            row = score(name, models[name], diversity if name in ("m5", "m6") else None)
            old = RECOMMENDATION / "results/validation" / f"{name}_validation.json"
            expected = json.loads(old.read_text(encoding="utf8"))["metrics"]
            for key, value in expected.items():
                if key != "mean_latency_ms" and not np.isclose(row[key], value, rtol=0, atol=1e-9):
                    raise ValueError(f"Baseline mismatch: {name} {key}")
        content = ContentCosine(ids, {**vectors, **extra}, {**masks, **valid})
        both = ["genre", "release_year"]
        for fields in (["genre"], ["release_year"], both):
            score("m3+" + "+".join(fields),
                  partial(content.recommend, features=report["m3_base"] + fields))
        recommend = partial(content.recommend, features=report["m3_base"] + both)
        results["m4+genre+release_year"] = training["metrics"]
        mmr = MMR(ids, vectors["emotion"], masks["emotion"])
        for label, m3, m4 in (("m3", recommend, models["m4"]),
                              ("m4", models["m3"], tower.recommend),
                              ("both", recommend, tower.recommend)):
            hybrid = HybridRRF(ids, [models["m1"], models["m2"], m3, m4])
            rrf = partial(hybrid.recommend, k=report["rrf_k"])
            row = score("m5+" + label, rrf, mmr.diversity_at_10)
            reranked = score("m6+" + label, lambda s: mmr.rerank(rrf(s), report["lambda"]),
                             mmr.diversity_at_10)
            for key in ("recall@100", "unique_tracks@100"):
                if row[key] != reranked[key]:
                    raise ValueError(f"MMR mismatch: {key}")
    (folder / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf8")


if __name__ == "__main__":
    main()
