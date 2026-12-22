"""Collect paired ranking outcomes before accessing validation targets for scoring."""
import json
import random
from pathlib import Path
from time import perf_counter

from load_data import load_split
from music_conversation.experimental_engine import MusicEngine
from music_conversation.rerank import rerank, MODEL, OPTIONS, TIMEOUT

ROOT = Path(__file__).parent / "results"


def sample():
    val = sorted((q for q in load_split()[2] if q["split"] == "val"), key=lambda q: q["playlist_id"])
    assert len(val) == 341
    return random.Random(3008).sample(val, 30)


def artist_names(row):
    return [a.strip() for a in row["artist"].split(",") if a.strip()]


def collect(dest):
    with dest.open("x", encoding="utf8") as f:
        model = MusicEngine()
        for i, q in enumerate(sample(), 1):
            seeds = q["seed_ids"]
            artist = artist_names(model.model.metadata(seeds[0]))[0]
            state = dict(seed_ids=seeds, excluded_ids=q["excluded_ids"], status="ready",
                         hard_constraints={}, soft_preferences={"artists": [artist]}, similar_artists=[])
            _, pool = model.retrieve(state)
            assert len(pool) == 20
            start = perf_counter()
            order, fallback = rerank(pool, state)
            ms = round((perf_counter()-start)*1000, 2)
            row = dict(playlist_id=q["playlist_id"], seeds=seeds, artist=artist, model=MODEL,
                       options=OPTIONS, timeout=TIMEOUT, fallback=fallback, ms=ms,
                       m7=[r["track_id"] for r in pool], m8=[r["track_id"] for r in order],
                       same_artist=[r["track_id"] for r in pool if artist in artist_names(r)])
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
            f.flush()
            print(i, ms, fallback, flush=True)


if __name__ == "__main__":
    import sys
    if not sys.argv[1].isidentifier():
        raise ValueError("Choose a new run name")
    collect(ROOT / (sys.argv[1]+".jsonl"))
