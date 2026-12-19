"""Kiểm tra phần bổ sung V5."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from load_v5 import load_lyrics, load_v5
from load_v2 import load_split


def check_holdout(ids):
    matrices, mapping, queries = load_split("holdout")
    source = ROOT / "source/holdout"
    plan = json.loads((source / "plan.json").read_text())
    reserved = {Path(u).stem for u in plan["test_urls"]}
    assert reserved == set(json.loads((source / "test_done.json").read_text()))
    raw = [json.loads(s) for s in (source / "test.jsonl").read_text(encoding="utf8").splitlines()]
    reserved.update(r["playlist_id"] for r in raw)
    assert not reserved.intersection(mapping["train"] + mapping["val"])
    assert set(mapping["test"]) <= {r["playlist_id"] for r in raw}
    groups = {}
    for split, labels in mapping.items():
        mat = matrices[split]
        assert mat.shape == (len(labels), len(ids)) and (mat.data == 1).all()
        for i, pid in enumerate(labels):
            assert pid not in groups
            songs = {ids[j] for j in mat[i].indices}
            assert len(songs) >= (2 if split == "train" else 4)
            for other in groups.values():
                overlap = len(songs & other)
                assert overlap < .9 * (len(songs) + len(other) - overlap)
            groups[pid] = songs
    assert sorted(q["playlist_id"] for q in queries) == sorted(mapping["val"] + mapping["test"])
    for q in queries:
        assert q["playlist_id"] in mapping[q["split"]]
        seeds, targets = set(q["seed_ids"]), set(q["target_ids"])
        assert len(seeds) == 3 and targets and not seeds & targets
        assert seeds == set(q["excluded_ids"])
        assert seeds | targets == groups[q["playlist_id"]]
    stats = json.loads((ROOT / "data/splits/holdout/stats.json").read_text())
    support = matrices["train"].getnnz(axis=0)
    warm = {ids[j] for j in np.flatnonzero(support)}
    targets = [i for q in queries if q["split"] == "test" for i in q["target_ids"]]
    assert stats["targets"] == len(targets) and stats["cold"] == sum(i not in warm for i in targets)
    assert stats["singleton"] == (support == 1).sum() and stats["train_items"] == len(warm)
    print("PASS: internal holdout", stats)


def main():
    base = ROOT / "data/v5"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest.items():
        with (base / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
    ids = json.loads((ROOT / "data/processed/track_ids.json").read_text(encoding="utf8"))
    check_holdout(ids)
    train, test, train_ids, test_ids, queries = load_v5()
    assert train.shape == (len(train_ids), len(ids))
    assert test.shape == (len(test_ids), len(ids))
    assert len(set(train_ids)) == len(train_ids)
    assert len(set(test_ids)) == len(test_ids)
    assert not set(train_ids) & set(test_ids)
    legacy = json.loads((ROOT / "data/splits/full/playlist_ids.json").read_text())
    assert train_ids[:len(legacy["train"])] == legacy["train"]
    assert not (set(train_ids) | set(test_ids)) & set(legacy["val"] + legacy["test"])
    assert [q["playlist_id"] for q in queries] == test_ids
    stats = json.loads((base / "stats.json").read_text())
    support = train.getnnz(axis=0)
    assert stats["train_singleton_after"] == (support == 1).sum()
    assert stats["train_items_after"] == (support > 0).sum()
    index = {i: j for j, i in enumerate(ids)}
    for q in queries:
        assert q["seed_ids"] == q["excluded_ids"] and q["target_ids"]
        assert len(q["seed_ids"]) == {"main": 3, "single_seed": 1}[q["task"]]
        row = test_ids.index(q["playlist_id"])
        assert not set(q["excluded_ids"]) & set(q["target_ids"])
        assert set(test[row].indices) == {index[i] for i in q["excluded_ids"] + q["target_ids"]}
    lyric_ids, vectors = load_lyrics()
    with (base / "language_review.csv").open(encoding="utf8", newline="") as f:
        reviews = list(csv.DictReader(f))
    assert len(reviews) == len({r["track_id"] for r in reviews}) == stats["lyrics_reviewed"]
    assert {r["track_id"] for r in reviews} <= index.keys()
    assert sorted(r["track_id"] for r in reviews if r["has_vector"] == "True") == lyric_ids
    assert len(lyric_ids) == stats["lyrics_vectors"]
    for r in reviews:
        if "review_language" in r:
            expected = r["proposed"] if r["proposed"] == r["old_language"] else "unknown"
            assert r["review_language"] == expected
    assert len(set(lyric_ids)) == len(lyric_ids) == len(vectors)
    assert set(lyric_ids) <= index.keys()
    assert vectors.shape == (len(lyric_ids), 1024)
    if len(vectors):
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    print("PASS: V5 hashes, disjoint splits, query alignment, lyric vectors")


if __name__ == "__main__":
    main()
