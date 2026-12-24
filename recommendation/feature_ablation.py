"""Huấn luyện hai cấu hình M4 còn thiếu trên Full Train và đánh giá trên Validation."""
import json
import subprocess
import sys
from datetime import datetime, timezone

from load_data import load_catalog, load_split
from recommendation.final_eval import ROOT, RECOMMENDATION, checked_queries, write_once
from recommendation.metadata_validation import metadata_vectors, tower_input
from recommendation.run_experiment import run_two_tower
from recommendation.runtime import runtime_info
from recommendation.verify import METADATA_SOURCE_COMMIT, validation_source


def main():
    subprocess.run([sys.executable, "-B", "scripts/validate.py"], cwd=ROOT, check=True)
    source = validation_source()
    if source["data_commit"] != METADATA_SOURCE_COMMIT:
        raise ValueError("Expected metadata V6 27a0b04")
    matrices, mapping, queries = load_split()
    val = checked_queries(mapping, queries, "val")
    tracks, vectors, masks = load_catalog()
    ids = [t["track_id"] for t in tracks]
    extra, _, columns = metadata_vectors(tracks)
    folder = ROOT / "exports/feature_ablation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    base = json.loads((RECOMMENDATION / "results/validation/m4_validation.json").read_text(encoding="utf8"))
    combined = json.loads((RECOMMENDATION / "results/metadata/validation.json").read_text(encoding="utf8"))
    trials = {"emotion": base, "both": combined["m4_training"]}
    runtime = runtime_info()
    for field in ("genre", "release_year"):
        print(field, flush=True)
        x = tower_input(vectors["emotion"], extra, [field])
        result = run_two_tower(matrices["train"], val, ids, {"emotion": x}, masks, folder)
        result["feature"] = ["emotion", field]
        trials[field] = result
        write_once(folder / f"{field}.json", result)
    summary = {}
    for name, trial in trials.items():
        for key in ("settings", "max_epochs", "patience", "pairs_per_epoch"):
            if trial[key] != base[key]:
                raise ValueError(f"M4 mismatch: {name} {key}")
        summary[name] = {k: trial[k] for k in ("best_epoch", "metrics")}
        summary[name]["recall_by_epoch"] = [r["recall@100"] for r in trial["trials"].values()]
    write_once(folder / "features.json", {**source, "split": "val", "dataset": "V6 Full",
               "runtime": runtime, "settings": base["settings"], "columns": columns,
               "max_epochs": base["max_epochs"], "patience": base["patience"], "variants": summary})


if __name__ == "__main__":
    main()
