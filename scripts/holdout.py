"""Dựng lại holdout nội bộ trên danh mục cố định từ bản chụp Zing."""
import csv
import json
import random
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix, save_npz

from collect_v5 import ROOT, ident, lines, write_lines

source = ROOT / "source/holdout"
out = ROOT / "data/splits/holdout"
catalog = ROOT / "data/processed"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    plan = read(source / "plan.json")
    reserved = {ident(u) for u in plan["test_urls"]}
    index = {t: i for i, t in enumerate(read(catalog / "track_ids.json"))}
    with (catalog / "aliases.csv").open(encoding="utf8", newline="") as f:
        aliases = {r["original_id"]: r["canonical_id"] for r in csv.DictReader(f)}
    rows = {"train": {}, "val": {}, "test": {}}
    seen = {}
    inverted = defaultdict(list)
    queries = []

    def add(split, pid, tracks):
        songs = {aliases.get(i, i) for i in tracks} & index.keys()
        if pid in seen or len(songs) < (2 if split == "train" else 4):
            return
        counts = Counter(k for t in songs for k in inverted[t])
        if any(n >= plan["jaccard"] * (len(songs) + len(seen[k]) - n)
               for k, n in counts.items()):
            return
        seen[pid] = rows[split][pid] = songs
        for t in songs:
            inverted[t].append(pid)
        if split != "train":
            ids = sorted(songs)
            random.Random(plan["query_seed"] + ":" + pid).shuffle(ids)
            n = plan["seeds"]
            queries.append(dict(split=split, task="main", playlist_id=pid,
                                seed_ids=ids[:n], excluded_ids=ids[:n],
                                target_ids=ids[n:], requested_seeds=n))

    raw = lines(source / "test.jsonl")
    for r in sorted(raw, key=lambda x: x["playlist_id"]):
        assert r["requested_url"] in plan["test_urls"]
        reserved.add(r["playlist_id"])
        add("test", r["playlist_id"], r["track_ids"])
    old = lines(catalog / "playlists.jsonl")
    # Preserve original validation and withhold the legacy test.
    excluded = reserved | {r["playlist_id"] for r in old if r["split"] != "train"}
    for split in ("val", "train"):
        for r in old:
            if r["split"] == split and r["playlist_id"] not in reserved:
                add(split, r["playlist_id"], r["track_ids"])
    for r in sorted(lines(ROOT / "source/collected.jsonl"), key=lambda x: x["playlist_id"]):
        if r["playlist_id"] not in excluded and len(r["tracks"]) >= 5:
            add("train", r["playlist_id"], [t["track_id"] for t in r["tracks"]])
    for r in lines(ROOT / "source/v5/train.jsonl"):
        if r["playlist_id"] not in excluded:
            add("train", r["playlist_id"], r["track_ids"])
    out.mkdir(exist_ok=True)
    for split, playlists in rows.items():
        pairs = [(j, index[t]) for j, songs in enumerate(playlists.values()) for t in songs]
        ri, ci = zip(*pairs)
        matrix = csr_matrix((np.ones(len(pairs), dtype=np.float32), (ri, ci)),
                            shape=(len(playlists), len(index)))
        save_npz(out / (split + ".npz"), matrix)
    write_lines(out / "queries.jsonl", queries)
    mapping = {k: list(v) for k, v in rows.items()}
    support = Counter(t for songs in rows["train"].values() for t in songs)
    targets = [t for q in queries if q["split"] == "test" for t in q["target_ids"]]
    stats = dict(planned=len(plan["test_urls"]), collected=len(raw),
                 playlists={k: len(v) for k, v in rows.items()},
                 train_pairs=sum(support.values()), train_items=len(support),
                 singleton=sum(n == 1 for n in support.values()),
                 cold=sum(t not in support for t in targets), targets=len(targets))
    for name, value in [("playlist_ids", mapping), ("stats", stats)]:
        (out / (name + ".json")).write_text(json.dumps(value, indent=2), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    main()
