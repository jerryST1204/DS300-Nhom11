"""Extract 28 audio features from authorized local recordings, with resume."""
import argparse
import csv
import re
import sqlite3
from pathlib import Path

COLS = (["tempo"] + [f"chroma_{i:02d}" for i in range(1, 13)]
        + [f"mfcc_{i:02d}" for i in range(1, 14)]
        + ["spectral_centroid", "zero_crossing_rate"])
EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")


def extract(path):
    import librosa
    import numpy as np

    y, sr = librosa.load(path, sr=22050, mono=True, duration=30)
    if len(y) < sr * 5 or not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Audio is too short or invalid")
    spectrum = np.abs(librosa.stft(y))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    values = np.array([
        float(np.asarray(tempo).reshape(-1)[0]),
        *librosa.feature.chroma_stft(S=spectrum, sr=sr).mean(axis=1),
        *librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1),
        librosa.feature.spectral_centroid(S=spectrum, sr=sr).mean(),
        librosa.feature.zero_crossing_rate(y).mean(),
    ], dtype=np.float32)
    if len(values) != len(COLS) or not np.isfinite(values).all():
        raise ValueError("Invalid features")
    return values.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.audio_dir.is_dir():
        parser.error("Audio directory does not exist")
    try:
        import librosa  # Fail before opening the checkpoint if dependencies are missing.
    except ImportError:
        parser.error("Install audio dependencies from audio_jobs/requirements.txt first")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["track_id"] for r in rows]
    set_ids = set(ids)
    if len(set_ids) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in ids):
        parser.error("Invalid or duplicate track IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.output / "progress.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, status TEXT, detail TEXT, features TEXT)")
        import json
        for n, track_id in enumerate(ids, 1):
            saved = db.execute("SELECT status FROM results WHERE id=?", (track_id,)).fetchone()
            if saved and saved[0] == "success":
                continue
            path = next((args.audio_dir / (track_id + ext) for ext in EXTENSIONS
                         if (args.audio_dir / (track_id + ext)).is_file()), None)
            status, detail, features = "missing", "Local recording unavailable", None
            if path:
                try:
                    features = json.dumps(extract(path), allow_nan=False)
                    status, detail = "success", ""
                except Exception as exc:
                    status, detail = "error", str(exc)[:300]
            with db:
                db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?)",
                           (track_id, status, detail, features))
            if n % 100 == 0:
                print(n, "/", len(ids), flush=True)
        with (args.output / "features.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", *COLS])
            for track_id, features in db.execute("SELECT id, features FROM results WHERE status='success' ORDER BY id"):
                if track_id in set_ids:
                    writer.writerow([track_id, *json.loads(features)])
        print(dict(db.execute("SELECT status, COUNT(*) FROM results GROUP BY status")), flush=True)


if __name__ == "__main__":
    main()
