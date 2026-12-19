"""Đọc phần bổ sung V5, giữ song_id theo danh mục V4."""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parent / "data/v5"


def load_v5():
    queries = [json.loads(line) for line in (ROOT / "test_queries.jsonl").read_text(encoding="utf8").splitlines()]
    train_ids = json.loads((ROOT / "train_playlist_ids.json").read_text(encoding="utf8"))
    test_ids = json.loads((ROOT / "test_playlist_ids.json").read_text(encoding="utf8"))
    return load_npz(ROOT / "train.npz"), load_npz(ROOT / "test.npz"), train_ids, test_ids, queries


def load_lyrics():
    ids = json.loads((ROOT / "lyrics_track_ids.json").read_text(encoding="utf8"))
    return ids, np.load(ROOT / "lyrics.npy", mmap_mode="r")
