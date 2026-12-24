"""Check exact SiTunes–Zing matches before using any external ratings."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from assistant.nlu import words
from experiments.dialogue.nct_holdout import ROOT

SOURCE = "https://raw.githubusercontent.com/JiayuLi-997/SiTunes_dataset/main/SiTunes/"
FILES = ("music_metadata/music_info_withname.csv", *(f"Stage{i}/interactions.csv" for i in (1, 2, 3)))


def item_id(value):
    return str(int(float(value)))


def audit(metadata, stages, catalog):
    index = defaultdict(set)
    for row in catalog:
        index[words(row["title"]), words(row["artist"])].add(row["track_id"])
        for artist in row["artist"].split(", "):
            index[words(row["title"]), words(artist)].add(row["track_id"])
    matches = {}
    for row in metadata:
        ids = index[words(row["music"]), words(row["singer"])]
        if len(ids) == 1:
            matches[item_id(row["i_id_c"])] = next(iter(ids))
    result = {}
    for stage, rows in enumerate(stages, 1):
        found = [r for r in rows if item_id(r["item_id"]) in matches and r["rating"].strip()]
        result[str(stage)] = dict(interactions=len(rows), matched_ratings=len(found),
                                  matched_users=len({r["user_id"] for r in found}),
                                  ratings=dict(Counter(r["rating"] for r in found)))
    return dict(metadata_rows=len(metadata), unique_matched_items=len(matches), stages=result)


def run(folder):
    import requests
    folder.mkdir(parents=True, exist_ok=True)
    hashes, tables = {}, []
    for name in FILES:
        path = folder / name
        if not path.exists():
            response = requests.get(SOURCE + name, timeout=30)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as f:
            tables.append(list(csv.DictReader(f)))
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        result = audit(tables[0], tables[1:], csv.DictReader(f))
    return dict(source=SOURCE, sha256=hashes, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / ".work/situnes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.cache)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
