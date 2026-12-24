"""Kiểm chứng trên validation, khóa cấu hình rồi chấm Test Full một lần."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import subprocess
import sys

from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.evaluator import score_queries
from recommendation.models.hybrid_rrf import build_from_settings
from recommendation.models.mmr import MMR
from recommendation.models.popularity import MostPopular


RECOMMENDATION = Path(__file__).resolve().parent
ROOT = RECOMMENDATION.parent
TEST_DIR = RECOMMENDATION / "results/test"
LOCK = TEST_DIR / "frozen_config.json"
LOCK_HASH = TEST_DIR / "frozen_config.sha256"
RESULT = TEST_DIR / "full_test.json"
CHECKPOINT = TEST_DIR / "frozen_m4.npz"
CURRENT_SOURCE = TEST_DIR / "current_source.json"
NAMES = [f"m{i}" for i in range(7)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, data):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def checked_queries(mapping, queries, split):
    subset = [q for q in queries if q["split"] == split]
    expected = {"val": 341, "test": 158}[split]
    ids = [q["playlist_id"] for q in subset]
    if len(ids) != expected or len(set(ids)) != expected or ids != mapping[split]:
        raise ValueError("Unexpected Full query count or order")
    if set(ids).intersection(mapping["train"]):
        raise ValueError("Train and evaluation playlists overlap")
    for q in subset:
        seeds, targets = set(q["seed_ids"]), set(q["target_ids"])
        if len(seeds) != 3 or seeds != set(q["excluded_ids"]) or not targets or seeds & targets:
            raise ValueError("Invalid Full query")
    return subset


def selected_settings(reports):
    commit = reports["m0"]["data_commit"]
    settings = {}
    for name, report in reports.items():
        if (report["data_commit"] != commit or report["dataset"] != "V6 Full"
                or report["split"] != "val" or report["metrics"]["queries"] != 341
                or not report["model"].startswith(name.upper() + " ")):
            raise ValueError(f"Unexpected validation report: {name}")
        if name != "m0":
            trials = report["trials"]
            field = {"m1": "best_k", "m2": "best_factors", "m3": "best_config",
                     "m4": "best_epoch", "m5": "best_k", "m6": "proposed_lambda"}[name]
            best = str(report[field])
            if name == "m6":
                baseline = trials["1.0"]
                improved = [k for k, t in trials.items()
                            if t["ild@10"] > baseline["ild@10"]
                            and t["recall@100"] == baseline["recall@100"]]
                chosen = max(improved, key=lambda k: trials[k]["ndcg@10"], default="1.0")
            else:
                chosen = max(trials, key=lambda k: trials[k]["recall@100"])
            if chosen != best or report["metrics"] != trials[best]:
                raise ValueError(f"Validation selection mismatch: {name}")
        settings[name] = {k: v for k, v in report.items() if k not in
                          ("trials", "metrics", "loss", "coverage", "warm_validation_coverage",
                           "latency_scope", "dataset", "split")}
    m6 = settings["m6"]
    m6["lambda"] = m6.pop("proposed_lambda")
    m6["selection"] = m6["selection"].removeprefix("provisional: ")
    return settings


def build_models(settings, train, ids, vectors, masks, *, collaborative=None, lyrics_weight=None):
    hybrid, sources = build_from_settings(ROOT, ids, vectors, masks,
                                          *(settings[n] for n in NAMES[1:5]), collaborative=collaborative,
                                          lyrics_weight=lyrics_weight)
    k = settings["m5"]["best_k"]
    if (sources != settings["m5"]["sources"] or sources != settings["m6"]["sources"]
            or k != settings["m6"]["rrf_k"]):
        raise ValueError("Inconsistent hybrid inputs")
    mmr = MMR(ids, vectors["emotion"], masks["emotion"])
    rrf = partial(hybrid.recommend, k=k)

    def rerank(seeds, *, evidence=None):
        return mmr.rerank(rrf(seeds, evidence=evidence), settings["m6"]["lambda"])

    models = [MostPopular(train, ids).recommend, *hybrid.recommenders, rrf, rerank]
    return dict(zip(NAMES, models, strict=True)), mmr.diversity_at_10


def evaluate(settings, split):
    matrices, mapping, queries = load_split()
    subset = checked_queries(mapping, queries, split)
    tracks, vectors, masks = load_catalog()
    ids = [row["track_id"] for row in tracks]
    results = {}
    with threadpool_limits(limits=1, user_api="blas"):
        models, diversity = build_models(settings, matrices["train"], ids, vectors, masks)
        for name, recommend in models.items():
            results[name] = score_queries(recommend, subset, ids,
                                          diversity=diversity if name in ("m5", "m6") else None)
    for key in ("recall@100", "unique_tracks@100"):
        if results["m5"][key] != results["m6"][key]:
            raise ValueError("MMR candidate set mismatch")
    return results


def fingerprints():
    paths = [ROOT / "data/manifest.json", ROOT / "load_data.py", ROOT / "scripts/validate.py"]
    paths.extend(p for p in RECOMMENDATION.glob("*.py") if not p.name.startswith("test_"))
    paths.extend((RECOMMENDATION / "models").glob("*.py"))
    # Git may check out Python files with CRLF on Windows.
    return {p.relative_to(ROOT).as_posix():
            (hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             if p.suffix == ".py" else digest(p)) for p in sorted(paths)}


def check_current_source():
    """Check the reorganized source separately from the historical experiment lock."""
    recorded = json.loads(CURRENT_SOURCE.read_text(encoding="utf8"))
    if fingerprints() != recorded["sha256"]:
        raise ValueError("Current source differs from the recorded reorganization snapshot")


def freeze():
    if any(p.exists() for p in (LOCK, LOCK_HASH, RESULT, CHECKPOINT)):
        raise FileExistsError("Frozen artifacts already exist")
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    reports = {n: json.loads((RECOMMENDATION / "results/validation" / f"{n}_validation.json").read_text(encoding="utf8"))
               for n in NAMES}
    settings = selected_settings(reports)
    checkpoint = ROOT / settings["m4"]["checkpoint"]
    before = fingerprints()
    weights_hash = digest(checkpoint)
    replay = evaluate(settings, "val")
    for n in NAMES:
        for key, value in reports[n]["metrics"].items():
            if key != "mean_latency_ms" and replay[n][key] != value:
                raise ValueError(f"Validation replay mismatch: {n} {key}")
        print(f"{n}: validation reproduced", flush=True)
    if before != fingerprints() or weights_hash != digest(checkpoint):
        raise ValueError("Inputs changed during validation replay")
    with CHECKPOINT.open("xb") as stream:
        stream.write(checkpoint.read_bytes())
    settings["m4"]["checkpoint"] = CHECKPOINT.relative_to(ROOT).as_posix()
    write_once(LOCK, {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "data_commit": settings["m0"]["data_commit"], "dataset": "V6 Full",
        "selection_split": "val", "validation_queries": 341, "primary": "recall@100",
        "settings": settings, "sha256": before, "checkpoint_sha256": weights_hash,
    })
    with LOCK_HASH.open("x", encoding="ascii") as stream:
        stream.write(digest(LOCK) + "\n")
    print("Locked", digest(LOCK))


def final_test():
    if RESULT.exists():
        raise FileExistsError("Test results already saved")
    lock_hash = digest(LOCK)
    if lock_hash != LOCK_HASH.read_text(encoding="ascii").strip():
        raise ValueError("Frozen configuration changed")
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    check_current_source()
    if digest(CHECKPOINT) != frozen["checkpoint_sha256"]:
        raise ValueError("Frozen code, data manifest or weights changed")
    metrics = evaluate(frozen["settings"], "test")
    warm = [q for q in load_split("warm")[2] if q["split"] == "test"]
    write_once(RESULT, {
        "scored_utc": datetime.now(timezone.utc).isoformat(),
        "data_commit": frozen["data_commit"], "config_sha256": lock_hash,
        "dataset": "V6 Full", "split": "test", "blas_threads": 1,
        "warm_retained": {"queries": len(warm), "targets": sum(len(q["target_ids"]) for q in warm)},
        "metrics": metrics,
    })
    print(RESULT.read_text(encoding="utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "test"])
    args = parser.parse_args()
    subprocess.run([sys.executable, "-B", "scripts/validate.py"], cwd=ROOT, check=True)
    if args.stage == "freeze":
        freeze()
    else:
        final_test()
