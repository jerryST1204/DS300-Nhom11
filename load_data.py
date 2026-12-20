"""Đọc dữ liệu DS300."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

BASE = Path(__file__).resolve().parent / "data"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class ShardedVectors:
    """Read row-aligned NumPy shards from ordinary Git files."""
    def __init__(self, root, name):
        self.parts = [np.load(p, mmap_mode='r') for p in sorted(root.glob(name + '.*.npy'))]
        if not self.parts:
            raise FileNotFoundError(name)
        self.ends = np.cumsum([len(p) for p in self.parts])
        self.shape = (int(self.ends[-1]), self.parts[0].shape[1])
        self.dtype = self.parts[0].dtype

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        a = np.concatenate(self.parts, axis=0)
        return a.astype(dtype, copy=False) if dtype is not None else a

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            i = int(key)
            if i < 0:
                i += len(self)
            if not 0 <= i < len(self):
                raise IndexError(i)
            part = int(np.searchsorted(self.ends, i, side='right'))
            start = int(self.ends[part - 1]) if part else 0
            return self.parts[part][i - start]
        if isinstance(key, slice) and key.step in (None, 1):
            start, stop, _ = key.indices(len(self))
            result = []
            offset = 0
            for part, end in zip(self.parts, self.ends):
                lo, hi = max(start, offset), min(stop, int(end))
                if hi > lo:
                    result.append(part[lo - offset:hi - offset])
                offset = int(end)
            return np.concatenate(result) if result else np.empty((0, self.shape[1]), self.dtype)
        return np.asarray(self)[key]


def load_vectors(root, name):
    return ShardedVectors(root, name)


def load_catalog():
    with (BASE / "processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    root = BASE / "embeddings"
    vectors = {
        key: load_vectors(root, key)
        for key in ["emotion", "summary"]
    }
    with np.load(root / "masks.npz") as f:
        masks = dict(f)
    lyric_ids, _ = load_lyrics()
    lookup = set(lyric_ids)
    masks["lyrics"] = np.array([r["track_id"] in lookup for r in tracks])
    return tracks, vectors, masks


def load_lyrics():
    root = BASE / "embeddings"
    return read(root / "lyrics_track_ids.json"), np.load(root / "lyrics.npy", mmap_mode="r")


def load_split(k=0):
    root = BASE / "splits"
    if k == "selected":
        k = read(root / "kcore/selected.json")["k"]
    if k not in (0, 2, 3, 5, "warm", "full"):
        raise ValueError(k)
    folder = root / ("full" if k == 0 else k if isinstance(k, str) else f"kcore/k{k}")
    mapping = read(folder / "playlist_ids.json")
    with (folder / "queries.jsonl").open(encoding="utf8") as f:
        queries = list(map(json.loads, f))
    return {s: load_npz(folder / (s + ".npz")) for s in mapping}, mapping, queries


if __name__ == "__main__":
    tracks, vectors, masks = load_catalog()
    for k in [0, "selected"]:
        matrices, ids, queries = load_split(k)
        assert len(tracks) == matrices["train"].shape[1] == len(vectors["emotion"])
        print(k, matrices["train"].shape, len(queries))
