"""Audit CPCD test overlap with Zing. No CPCD ratings enter the model."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from assistant.nlu import words
from experiments.dialogue.nct_holdout import ROOT


def audit(dialogs, catalog):
    index = defaultdict(set)
    for row in catalog:
        for artist in row["artist"].split(", "):
            index[words(row["title"]), words(artist)].add(row["track_id"])
    matched, judged_tracks, counts = set(), set(), dict(dialogs=0, judged_dialogs=0, judged_pairs=0,
                                  liked=0, disliked=0, turns_with_prior_matched_likes=0)
    for d in dialogs:
        counts["dialogs"] += 1
        mapping = {}
        for key, track in d["tracks"].items():
            ids = set().union(*(index.get((words(track["track_titles"]), words(a)), set())
                                for a in track["track_artists"]))
            if len(ids) == 1:
                mapping[key] = next(iter(ids))
        matched.update(mapping.values())
        liked = {x for t in d["turns"] for x in t["liked_results"]} & mapping.keys()
        disliked = {x for t in d["turns"] for x in t["disliked_results"]} & mapping.keys()
        judged_tracks.update(mapping[x] for x in liked | disliked)
        counts["judged_dialogs"] += bool(liked | disliked)
        counts["judged_pairs"] += len(liked | disliked)
        counts["liked"] += len(liked)
        counts["disliked"] += len(disliked)
        prior = set()
        for t in d["turns"]:
            judged = set(t["liked_results"]) | set(t["disliked_results"])
            counts["turns_with_prior_matched_likes"] += bool(prior and judged & mapping.keys())
            prior.update(set(t["liked_results"]) & mapping.keys())
    return dict(**counts, unique_zing_tracks=len(matched), unique_judged_zing_tracks=len(judged_tracks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dialogs", type=Path, help="CPCD test JSONL from Google Research")
    args = parser.parse_args()
    with args.dialogs.open(encoding="utf8") as f, (ROOT / "data/processed/tracks.csv").open(
            encoding="utf8", newline="") as catalog:
        result = audit(map(json.loads, f), csv.DictReader(catalog))
    print(json.dumps(result, indent=2))
