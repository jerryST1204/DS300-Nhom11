"""Kiểm tra phần bổ sung V5."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from load_v5 import load_lyrics, load_v5


def main():
    base = ROOT / "data/v5"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest.items():
        with (base / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
    ids = json.loads((ROOT / "data/processed/track_ids.json").read_text(encoding="utf8"))
    train, test, train_ids, test_ids, queries = load_v5()
    assert train.shape == (len(train_ids), len(ids))
    assert test.shape == (len(test_ids), len(ids))
    assert len(set(train_ids)) == len(train_ids)
    assert len(set(test_ids)) == len(test_ids)
    assert not set(train_ids) & set(test_ids)
    index = {i: j for j, i in enumerate(ids)}
    for q in queries:
        row = test_ids.index(q["playlist_id"])
        assert not set(q["excluded_ids"]) & set(q["target_ids"])
        assert set(test[row].indices) == {index[i] for i in q["excluded_ids"] + q["target_ids"]}
    lyric_ids, vectors = load_lyrics()
    assert len(set(lyric_ids)) == len(lyric_ids) == len(vectors)
    assert set(lyric_ids) <= index.keys()
    assert vectors.shape == (len(lyric_ids), 1024)
    if len(vectors):
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    print("PASS: V5 hashes, disjoint splits, query alignment, lyric vectors")


if __name__ == "__main__":
    main()
