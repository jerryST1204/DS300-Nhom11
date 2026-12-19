"""Tạo phần bổ sung V5 mà không thay đổi dữ liệu V4."""
import collections
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz, vstack

from collect_v5 import ROOT, WORK, lines, write_lines

OUT = ROOT / "data/v5"
SOURCE = ROOT / "source/v5"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    if not (WORK / "test_complete.sha256").exists() or not (WORK / "train.jsonl").exists():
        raise RuntimeError("Collect and freeze the test and train sources first")
    expected = (WORK / "test_complete.sha256").read_text(encoding="ascii").strip().lower()
    if digest(WORK / "test.jsonl") != expected:
        raise ValueError("Frozen test checksum changed")
    OUT.mkdir(exist_ok=True)
    SOURCE.mkdir(exist_ok=True)
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    index = {r["track_id"]: int(r["song_id"]) for r in tracks}
    with (ROOT / "data/processed/aliases.csv").open(encoding="utf8", newline="") as f:
        aliases = {r["original_id"]: r["canonical_id"] for r in csv.DictReader(f)}
    old = lines(ROOT / "data/processed/playlists.jsonl")
    known_ids = {r["playlist_id"] for r in old}
    seen_sets = []
    inverted = collections.defaultdict(list)

    def add(ids):
        n = len(seen_sets)
        seen_sets.append(ids)
        for i in ids:
            inverted[i].append(n)

    for r in old:
        add(set(r["track_ids"]))

    def near(ids):
        overlap = collections.Counter(j for i in ids for j in inverted[i])
        return any(n / (len(ids) + len(seen_sets[j]) - n) >= .9 for j, n in overlap.items())

    def accept(records, kind):
        selected = []
        rejected = collections.Counter()
        for r in sorted(records, key=lambda x: (x["playlist_id"], x["url"])):
            pid = r["playlist_id"]
            if pid in known_ids:
                rejected["known_id"] += 1
                continue
            ids = {aliases.get(i, i) for i in r["track_ids"]}
            mapped = ids & index.keys()
            if len(ids) < 5 or len(mapped) < 2:
                rejected["too_few_tracks"] += 1
                continue
            if near(mapped):
                rejected["near_duplicate"] += 1
                continue
            known_ids.add(pid)
            add(mapped)
            selected.append(dict(playlist_id=pid, title=r["title"], url=r["url"],
                                 track_ids=sorted(mapped), source_tracks=len(ids),
                                 unmapped_tracks=len(ids - mapped)))
        return selected, dict(rejected)

    # Train is frozen before inspecting test contents or filtering the test.
    collected_train = lines(WORK / "train.jsonl")
    baseline_support = load_npz(ROOT / "data/splits/full/train.npz").getnnz(axis=0)
    # Reuse previously collected public playlists that were excluded from V4.
    # Candidate selection uses only train support and existing IDs.
    reused = []
    for r in lines(ROOT / "source/collected.jsonl"):
        if r["playlist_id"] in known_ids or len(r["tracks"]) < 5:
            continue
        ids = {aliases.get(t["track_id"], t["track_id"]) for t in r["tracks"]}
        mapped = ids & index.keys()
        counts = [baseline_support[index[i]] for i in mapped]
        if len(mapped) >= 2 and sum(n > 0 for n in counts) >= 2 and 1 in counts:
            reused.append(dict(playlist_id=r["playlist_id"], title=r["title"],
                               url=r["url"], track_ids=sorted(ids)))
    train_raw = collected_train + reused
    train, train_rejected = accept(train_raw, "train")
    test_raw = lines(WORK / "test.jsonl")
    test, test_rejected = accept(test_raw, "test")
    write_lines(OUT / "train_extra.jsonl", train)
    write_lines(OUT / "test.jsonl", test)
    for name, rows in [("train_extra", train), ("test", test)]:
        ri, ci = [], []
        for j, row in enumerate(rows):
            ri.extend([j] * len(row["track_ids"]))
            ci.extend(index[i] for i in row["track_ids"])
        mat = csr_matrix((np.ones(len(ri), dtype=np.float32), (ri, ci)),
                         shape=(len(rows), len(index)))
        if name == "train_extra":
            base = load_npz(ROOT / "data/splits/full/train.npz")
            save_npz(OUT / "train.npz", vstack([base, mat], format="csr"))
        else:
            save_npz(OUT / "test.npz", mat)
        dump(OUT / (name + "_playlist_ids.json"), [r["playlist_id"] for r in rows])
    base_ids = json.loads((ROOT / "data/splits/full/playlist_ids.json").read_text(encoding="utf8"))["train"]
    dump(OUT / "train_playlist_ids.json", base_ids + [r["playlist_id"] for r in train])

    queries = []
    for row in test:
        ids = row["track_ids"].copy()
        random.Random("ds300-v5-query-42:" + row["playlist_id"]).shuffle(ids)
        n = 3 if len(ids) >= 4 else 1
        queries.append(dict(playlist_id=row["playlist_id"], task="main" if n == 3 else "single_seed",
                            seed_ids=ids[:n], excluded_ids=ids[:n], target_ids=ids[n:]))
    write_lines(OUT / "test_queries.jsonl", queries)
    before = load_npz(ROOT / "data/splits/full/train.npz").getnnz(axis=0)
    after = load_npz(OUT / "train.npz").getnnz(axis=0)
    targets = [i for q in queries for i in q["target_ids"]]
    cold = sum(after[index[i]] == 0 for i in targets)
    ev = lines(WORK / "lyrics_evidence.jsonl")
    ids, vecs = [], []
    for row in sorted(ev, key=lambda r: r["track_id"]):
        if row["has_vector"]:
            ids.append(row["track_id"])
            vecs.append(np.load(WORK / "lyric_vectors" / (row["track_id"] + ".npy")))
    np.save(OUT / "lyrics.npy", np.asarray(vecs, dtype=np.float32).reshape(-1, 1024))
    dump(OUT / "lyrics_track_ids.json", ids)
    with (OUT / "language_review.csv").open("w", encoding="utf8", newline="") as f:
        fields = ["track_id", "old_language", "proposed", "status", "words", "vi_hits", "en_hits", "url", "has_vector"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in ev:
            status = ("uncertain" if not row["proposed"] else
                      "supported_heuristic" if row["proposed"] == row["old_language"] else "needs_review")
            w.writerow(dict(row, status=status))
    stats = dict(train_raw=len(train_raw), reused_candidates=len(reused), train_added=len(train), train_rejected=train_rejected,
                 test_raw=len(test_raw), test_accepted=len(test), test_rejected=test_rejected,
                 train_singleton_before=int((before == 1).sum()), train_items_before=int((before > 0).sum()),
                 train_singleton_after=int((after == 1).sum()), train_items_after=int((after > 0).sum()),
                 test_targets=len(targets), test_cold=int(cold),
                 test_main_queries=sum(q["task"] == "main" for q in queries),
                 test_single_seed_queries=sum(q["task"] == "single_seed" for q in queries),
                 test_cold_fraction=float(cold / len(targets)) if targets else None,
                 test_unmapped=sum(r["unmapped_tracks"] for r in test),
                 lyrics_reviewed=len(ev), lyrics_vectors=len(ids),
                 language_status=dict(collections.Counter(
                     "uncertain" if not r["proposed"] else "supported_heuristic"
                     if r["proposed"] == r["old_language"] else "needs_review" for r in ev)))
    dump(OUT / "stats.json", stats)
    for filename in ["plan.frozen.json", "lyrics_plan.json", "test_complete.sha256",
                     "train.jsonl", "test.jsonl"]:
        shutil.copyfile(WORK / filename, SOURCE / filename)
    dump(OUT / "manifest.json", {p.name: digest(p) for p in OUT.iterdir()
                                 if p.is_file() and p.name != "manifest.json"})
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
