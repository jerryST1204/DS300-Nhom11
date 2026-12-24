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
        paths = sorted(root.glob(name + '.*.npy'))
        if root.resolve() == (BASE / 'embeddings').resolve():
            manifest = read(BASE / 'manifest.json')['sha256']
            paths = [p for p in paths if p.relative_to(BASE.parent).as_posix() in manifest]
        self.parts = [np.load(p, mmap_mode='r') for p in paths]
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


def song_index(tracks):
    """Resolve canonical, Huấn and legacy Zing IDs to the same catalog row."""
    lookup = {}
    for i, row in enumerate(tracks):
        if int(row["song_id"]) != i or not row["track_id"]:
            raise ValueError(f"Invalid catalog row {i}")
        for key in (row["track_id"], row["huan_id"]):
            if key and lookup.setdefault(key, i) != i:
                raise ValueError(f"Ambiguous ID {key}")
    with (BASE / "processed/aliases.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key, i = row["original_id"], lookup[row["canonical_id"]]
            if lookup.setdefault(key, i) != i:
                raise ValueError(f"Ambiguous alias {key}")
    with (BASE / "processed/audio_ids.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key, i = row["zing_song_id"], lookup[row["track_id"]]
            if lookup.setdefault(key, i) != i:
                raise ValueError(f"Ambiguous audio ID {key}")
    return lookup


AUDIO_COLUMNS = (["tempo"] + [f"chroma_{i:02d}" for i in range(1, 13)]
                 + [f"mfcc_{i:02d}" for i in range(1, 14)]
                 + ["spectral_centroid", "zero_crossing_rate"])


def load_audio(path, lookup, size):
    values = np.zeros((size, len(AUDIO_COLUMNS)), dtype=np.float32)
    present = np.zeros(size, dtype=bool)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"zing_song_id", "status", *AUDIO_COLUMNS}
        if missing := required.difference(reader.fieldnames or []):
            raise ValueError(f"Missing audio columns: {sorted(missing)}")
        for row in reader:
            key = (row["zing_song_id"] or "").strip()
            if row["status"] != "success" or key not in lookup:
                continue
            i = lookup[key]
            vector = np.array([row[k] for k in AUDIO_COLUMNS], dtype=np.float32)
            if not np.isfinite(vector).all() or not vector.any():
                raise ValueError(f"Invalid audio for {key}")
            if present[i] and not np.array_equal(values[i], vector):
                raise ValueError(f"Conflicting audio for {key}")
            values[i], present[i] = vector, True
    if not present.any():
        raise ValueError("No valid audio matched the catalog")
    return values, present


def load_catalog(audio_csv=None):
    with (BASE / "processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    root = BASE / "embeddings"
    vectors = {
        key: load_vectors(root, key)
        for key in ["emotion", "summary"]
    }
    with np.load(root / "masks.npz") as f:
        masks = dict(f)
    lookup = song_index(tracks)
    lyric_ids, lyrics = load_lyrics()
    rows = [lookup[t] for t in lyric_ids]
    if len(set(rows)) != len(rows) or len(rows) != len(lyrics):
        raise ValueError("Inconsistent lyric rows")
    vectors["lyrics"] = np.zeros((len(tracks), lyrics.shape[1]), dtype=lyrics.dtype)
    vectors["lyrics"][rows] = lyrics
    masks["lyrics"] = np.zeros(len(tracks), dtype=bool)
    masks["lyrics"][rows] = True
    if audio_csv is None:
        vectors["audio"] = np.load(root / "audio.npy", mmap_mode="r")
        masks["audio"] = np.load(root / "audio_mask.npy")
    else:
        vectors["audio"], masks["audio"] = load_audio(audio_csv, lookup, len(tracks))
    vectors["song_text"] = vectors["emotion"]
    masks["song_text"] = masks["emotion"]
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
