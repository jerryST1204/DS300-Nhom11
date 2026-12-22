"""Paired local LLM comparison on new validation playlists, with resumable output."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from load_data import load_split
from music_conversation.experimental_engine import MusicEngine
from music_conversation.hybrid_study import splits
from music_conversation.relevance import sample, artist_names
from music_conversation.phase9 import queries
from music_conversation.rerank import rerank
from music_conversation.scoring import score_pool, blend, MODEL
from music_recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from music_conversation.score_relevance import paired

ROOT = Path(__file__).parent / "results/evaluation"


def split_queries():
    used = {q["playlist_id"] for q in [*sample(), *queries("holdout"),
            *(q for group in splits().values() for q in group)]}
    remaining = sorted((q for q in load_split()[2] if q["split"] == "val" and
                        q["playlist_id"] not in used), key=lambda q: q["playlist_id"])
    random.Random(3011).shuffle(remaining)
    return dict(dev=remaining[:10], validation=remaining[10:20], holdout=remaining[20:40])


def collect(split, name):
    path = ROOT / (name + ".jsonl")
    qs = split_queries()[split]
    old = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    assert [r["id"] for r in old] == [q["playlist_id"] for q in qs[:len(old)]]
    engine = MusicEngine()
    with path.open("a", encoding="utf8") as f:
        for q in qs[len(old):]:
            seeds = [engine.model.metadata(x) for x in q["seed_ids"]]
            artist = artist_names(seeds[0])[0]
            state = dict(status="ready", seed_ids=q["seed_ids"], excluded_ids=q["excluded_ids"],
                hard_constraints={}, soft_preferences={"artists":[artist]}, similar_artists=[], quantity=10)
            raw, pool = engine.retrieve(state)
            pool = sorted(pool, key=lambda r:r["rank"] or 101)[:20]
            ids = [r["track_id"] for r in pool]
            assert len(ids) == 20 and all(r["rank"] for r in pool)
            same = {r["track_id"] for r in pool if artist in artist_names(r)}
            rankings = dict(M7=ids, artist_first=sorted(ids, key=lambda x:x not in same))
            start = perf_counter()
            ordered, err8 = rerank(pool, state)
            ms8 = round((perf_counter()-start)*1000, 1)
            rankings["M8"] = [r["track_id"] for r in ordered]
            start = perf_counter()
            scores, err9 = score_pool(pool, state, seeds, MODEL)
            ms9 = round((perf_counter()-start)*1000, 1)
            rankings["M9"] = [ids[i] for i in blend([r["rank"] for r in pool], scores, .75)]
            # Only now read the withheld targets.
            targets = q["target_ids"]
            metrics = {m:dict(ndcg10=ndcg_at_k(r, targets, 10),
                               recall10=recall_at_k(r, targets, 10),
                               hr10=hit_rate_at_k(r, targets, 10),
                               precision10=len(set(r[:10]) & set(targets))/10)
                       for m,r in rankings.items()}
            row = dict(id=q["playlist_id"], seeds=q["seed_ids"], artist=artist,
                       rankings=rankings, metrics=metrics, fallback=dict(M8=err8,M9=err9),
                       ms=dict(M8=ms8,M9=ms9), scores=scores)
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
            f.flush()
            print(split, len(old)+1, q["playlist_id"], err8, err9, flush=True)
            old.append(row)


def score(name):
    rows = [json.loads(s) for s in (ROOT/(name+".jsonl")).read_text(encoding="utf8").splitlines()]
    out = {}
    for method in rows[0]["metrics"]:
        out[method] = {k:sum(r["metrics"][method][k] for r in rows)/len(rows)
                       for k in rows[0]["metrics"][method]}
        out[method]["minus_M7"] = paired([r["metrics"][method]["ndcg10"] for r in rows],
                                        [r["metrics"]["M7"]["ndcg10"] for r in rows], seed=3011)
        out[method]["fallbacks"] = sum(bool(r["fallback"].get(method)) for r in rows)
        if method in ("M8","M9"):
            import numpy as np
            out[method]["p50_p95_ms"] = np.percentile([r["ms"][method] for r in rows], [50,95]).tolist()
    with (ROOT/(name+"_summary.json")).open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split", choices=("dev","validation","holdout","score"))
    p.add_argument("name")
    a=p.parse_args()
    if not a.name.isidentifier():
        raise ValueError("Invalid run name")
    score(a.name) if a.split=="score" else collect(a.split,a.name)

