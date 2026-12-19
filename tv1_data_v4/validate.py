"""Run python -B validate.py in the extracted handoff."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from load_v2 import load_vectors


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
    groups = {}
    rows = {}
    for r in lines(p / "playlists.jsonl"):
        assert groups.setdefault(r["group_id"], r["split"]) == r["split"]
        assert len(r["track_ids"]) == len(set(r["track_ids"])) >= (3 if r["category"] == "supplement" else 5)
        assert r["playlist_id"] not in rows
        rows[r["playlist_id"]] = r
    for k in [0, 2, 3, 5]:
        d = base / "splits" / ("full" if not k else "kcore/k" + str(k))
        active = set(read(d / "train_track_ids.json"))
        mapping = read(d / "playlist_ids.json")
        for split, labels in mapping.items():
            matrix = load_npz(d / (split + ".npz"))
            assert matrix.shape == (len(labels), len(ids)) and np.all(matrix.data == 1)
            if split == "train":
                support = matrix.getnnz(0)
                assert {ids[i] for i in np.flatnonzero(support)} == active
                assert (support[support > 0] >= k).all() and (
                    matrix.getnnz(1) >= k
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
    check(Path(__file__).resolve().parent)
