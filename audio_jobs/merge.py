"""Validate worker checkpoints and export new features to a separate CSV."""
import argparse
import csv
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from audio_jobs.extract import COLS

JOBS = Path(__file__).resolve().parent
OWNERS = ("local", "huan", "phu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True,
                        help="Folder containing local/, huan/, phu/ progress.sqlite")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    combined = {}
    for owner in OWNERS:
        with (JOBS / f"{owner}.csv").open(encoding="utf8", newline="") as f:
            allowed = {r["track_id"] for r in csv.DictReader(f)}
        path = (args.results / owner / "progress.sqlite").resolve()
        if not path.exists():
            print(owner, "checkpoint missing")
            continue
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for track_id, status, payload in db.execute("SELECT id,status,features FROM results"):
                if track_id not in allowed or track_id in combined:
                    raise ValueError("Unexpected or duplicate ID: " + track_id)
                if status != "success":
                    continue
                values = json.loads(payload)
                if len(values) != len(COLS) or not all(math.isfinite(v) for v in values) or not any(values):
                    raise ValueError("Invalid features: " + track_id)
                combined[track_id] = values
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", *COLS])
        writer.writerows([track_id, *values] for track_id, values in sorted(combined.items()))
    print("Validated new tracks:", len(combined), "->", args.output)


if __name__ == "__main__":
    main()
