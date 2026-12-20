"""Run python -B scripts/validate.py from the project root."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_data import load_vectors, load_split, load_lyrics
ROOT = Path(__file__).resolve().parents[1]


def check_holdout(ids):
    matrices, mapping, queries = load_split()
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
    stats = json.loads((ROOT / "reports/stats.json").read_text())["full"]
    support = matrices["train"].getnnz(axis=0)
    warm = {ids[j] for j in np.flatnonzero(support)}
    targets = [i for q in queries if q["split"] == "test" for i in q["target_ids"]]
    assert stats["targets"] == len(targets) and stats["cold"] == sum(i not in warm for i in targets)
    assert stats["singleton"] == (support == 1).sum() and stats["items"] == len(warm)
    print("PASS: internal holdout", stats)


def check(root):
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    def lines(path):
        return list(map(json.loads, path.read_text(encoding="utf8").splitlines()))

    base = root / "data"
    m = read(base / "manifest.json")
    for name, h in m["sha256"].items():
        with (root / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h, name
    p = base / "processed"
    tracks = list(
        csv.DictReader((p / "tracks.csv").read_text(encoding="utf8").splitlines())
    )
    ids = read(p / "track_ids.json")
    assert len(set(ids)) == len(ids) == len(tracks) == m["catalog"]
    assert ids == [x["track_id"] for x in tracks]
    ix = {t: i for i, t in enumerate(ids)}
    assert all(int(t["song_id"]) == j for j, t in enumerate(tracks))
    demo = read(p / "demo_90_10.json")
    assert len(set(demo)) == len(demo) > 0 and sum(
        tracks[ix[i]]["language"] == "en" for i in demo
    ) * 10 == len(demo)
    masks = np.load(base / "embeddings/masks.npz")
    for name in ["summary", "emotion"]:
        a = load_vectors(base / "embeddings", name)
        assert a.shape == (len(ids), 1024)
        for j in range(0, len(ids), 512):
            norms = np.linalg.norm(a[j : j + 512], axis=1)
            assert np.allclose(norms, masks[name][j : j + 512].astype(float), atol=1e-5)
    check_holdout(ids)
    lyric_ids, vectors = load_lyrics()
    reviews = list(csv.DictReader((p / "language_review.csv").open(encoding="utf8", newline="")))
    planned = read(root / "source/lyrics_plan.json") + read(root / "source/lyrics_extended.json")
    assert sorted(r["track_id"] for r in reviews) == sorted(planned)
    assert len(set(planned)) == len(planned) and set(planned) <= ix.keys()
    assert sorted(r["track_id"] for r in reviews if r["has_vector"] == "True") == lyric_ids
    assert vectors.shape == (len(lyric_ids), 1024)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    for r in reviews:
        assert r["old_language"] == tracks[ix[r["track_id"]]]["language"]
        assert r["review_language"] == (r["proposed"] if r["proposed"] == r["old_language"] else "unknown")
    groups = {}
    rows = {}
    for r in lines(p / "playlists.jsonl"):
        assert groups.setdefault(r["group_id"], r["split"]) == r["split"]
        assert len(r["track_ids"]) == len(set(r["track_ids"])) >= (2 if r["split"] == "train" else 4)
        assert r["playlist_id"] not in rows
        rows[r["playlist_id"]] = r
    for k in [0, "warm", 2, 3, 5]:
        d = base / "splits" / ("full" if not k else "warm" if k == "warm" else "kcore/k" + str(k))
        active = set(read(d / "train_track_ids.json"))
        mapping = read(d / "playlist_ids.json")
        for split, labels in mapping.items():
            matrix = load_npz(d / (split + ".npz"))
            assert matrix.shape == (len(labels), len(ids)) and np.all(matrix.data == 1)
            if split == "train":
                support = matrix.getnnz(0)
                assert {ids[i] for i in np.flatnonzero(support)} == active
                assert (support[support > 0] >= (2 if k == "warm" else k)).all() and (
                    matrix.getnnz(1) >= (1 if k == "warm" else k)
                ).all()
            for j, label in enumerate(labels):
                assert rows[label]["split"] == split
                expected = set(rows[label]["track_ids"])
                if k:
                    expected &= active
                assert {ids[i] for i in matrix[j].indices} == expected
        for q in lines(d / "queries.jsonl"):
            a = set(q["excluded_ids"])
            b = set(q["target_ids"])
            assert (
                q["split"] in ("val", "test")
                and q["playlist_id"] in mapping[q["split"]]
            )
            assert set(q["seed_ids"]) <= a and q["seed_ids"] and b and not a & b
            full = set(rows[q["playlist_id"]]["track_ids"])
            assert a | b == (full & active if k else full)
    audit = list(
        csv.DictReader(
            (root / "reports/review_191.csv").read_text(encoding="utf8").splitlines()
        )
    )
    assert len(audit) == len({t["track_id"] for t in audit}) == 191
    assert all(x["decision"] for x in audit)
    print(
        "PASS: hashes, catalog, 90/10 demo, embeddings, masks, groups, all CSR and queries, k=2/3/5, 191 decisions"
    )


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1])
