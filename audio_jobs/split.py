"""Create disjoint assignments for Zing tracks missing audio features."""
import csv
import hashlib
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOBS = Path(__file__).resolve().parent
OWNERS = ("local", "huan", "phu")
FIELDS = ("track_id", "title", "artist", "page_url", "duration")


def main():
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    mask = np.load(ROOT / "data/embeddings/audio_mask.npy")
    if len(mask) != len(tracks):
        raise ValueError("Audio mask and catalog differ")
    rows = []
    for track, has_audio in zip(tracks, mask):
        url = urlsplit(track["page_url"])
        if (not has_audio and track["source"] == "zing" and track["url_basis"] == "zing"
                and url.scheme == "https" and url.hostname in ("zingmp3.vn", "m.zingmp3.vn")):
            rows.append({k: track[k] for k in FIELDS})
    if len({r["track_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate track IDs")
    rows.sort(key=lambda r: hashlib.sha256(("ds300-audio-v1:" + r["track_id"]).encode()).digest())
    paths = [JOBS / (owner + ".csv") for owner in OWNERS]
    if any(p.exists() for p in paths):
        raise FileExistsError("Assignments already exist; preserve them for consistent work")
    for j, path in enumerate(paths):
        group = rows[j::len(OWNERS)]
        with path.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(group)
        print(OWNERS[j], len(group))


if __name__ == "__main__":
    main()
