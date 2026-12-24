"""Create a blind listening sheet disjoint from the existing 100 judgments."""
import csv
import hashlib
from pathlib import Path

from scripts.evaluate_listen100 import BASE, read


def main():
    previous = {r["track_id"] for r in read(BASE/"audit/listen100_template.csv")}
    predictions = read(BASE/"calibration/tracks.csv")
    candidates = [r for r in predictions if r["track_id"] not in previous]
    candidates.sort(key=lambda r: hashlib.sha256(("mood-holdout-2026:"+r["track_id"]).encode()).digest())
    tracks = {r["track_id"]:r for r in read(Path(".work/audio_lyrics_subset/tracks.csv"))}
    out = BASE/"audit/listen_holdout100.csv"
    with out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "title", "artist", "url", "labels", "uncertain"])
        for r in candidates[:100]:
            t = tracks[r["track_id"]]
            w.writerow([r["track_id"], r["title"], r["artist"], t["page_url"], "", ""])
    print(out)


if __name__ == "__main__":
    main()
