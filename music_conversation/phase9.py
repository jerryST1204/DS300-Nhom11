"""Collect M9 and M8 orders without consulting targets. Run from the project root."""
import json
import random
import sys
from time import perf_counter
from load_data import load_split
from music_conversation.experimental_engine import MusicEngine
from music_conversation.relevance import ROOT, artist_names, sample
from music_conversation.rerank import rerank
from music_conversation.scoring import MODELS, score_pool

GRID = (0, .25, .5, .75, 1)


def queries(split):
    old = sample()
    if split == "dev":
        return old[:10]
    if split != "holdout":
        raise ValueError(split)
    excluded = {q["playlist_id"] for q in old}
    rest = sorted((q for q in load_split()[2] if q["split"] == "val" and q["playlist_id"] not in excluded),
                  key=lambda q: q["playlist_id"])
    assert len(rest) == 311
    return random.Random(3009).sample(rest, 30)


def collect(split, folder):
    if split == "holdout" and not (folder / "selection.json").is_file():
        raise ValueError("Select on dev first")
    folder.mkdir(exist_ok=True)
    engine = MusicEngine()
    batches = {}
    for q in queries(split):
        seed_ids = q["seed_ids"]
        seeds = [engine.model.metadata(code) for code in seed_ids]
        artist = artist_names(seeds[0])[0]
        state = dict(seed_ids=seed_ids, excluded_ids=q["excluded_ids"], status="ready",
                     hard_constraints={}, soft_preferences={"artists": [artist]}, similar_artists=[])
        _, pool = engine.retrieve(state)
        assert len(pool) == 20
        batches[q["playlist_id"]] = (pool, state, seeds, artist)
    for label, model in [("small", MODELS[0]), ("large", MODELS[1])] + ([("m8", None)] if split == "holdout" else []):
        path = folder / f"{split}_{label}.jsonl"
        done = [json.loads(s)["id"] for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
        assert done == list(batches)[:len(done)]
        with path.open("a", encoding="utf8") as f:
            for i, (pid, (pool, state, seeds, artist)) in enumerate(batches.items(), 1):
                if pid in done:
                    continue
                t = perf_counter()
                if model:
                    scores, error = score_pool(pool, state, seeds, model)
                    extra = dict(scores=scores, model=model)
                else:
                    ranked, error = rerank(pool, state)
                    extra = dict(m8=[r["track_id"] for r in ranked])
                ms = round((perf_counter()-t)*1000, 1)
                row = dict(id=pid, seeds=state["seed_ids"], artist=artist,
                           pool=[r["track_id"] for r in pool], ranks=[r["rank"] for r in pool],
                           same=[r["track_id"] for r in pool if artist in artist_names(r)],
                           fallback=error, ms=ms, **extra)
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
                f.flush()
                print(split, label, i, error, ms, flush=True)


if __name__ == "__main__":
    split, name = sys.argv[1:]
    if not name.isidentifier() or not __debug__:
        raise ValueError("Invalid run")
    collect(split, ROOT / name)
