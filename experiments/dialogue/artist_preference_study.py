"""Test explicit artist preference on previously unused RECOMMENDATION validation playlists."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from load_data import load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.catalog_retrieval import diversify_artists
from assistant.engine import MusicEngine
from experiments.dialogue.nct_holdout import lines, read
from assistant.relevance import artist_names
from assistant.rerank import rerank
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
MANIFEST = ROOT / "artist_preference_manifest.json"
ROWS = ROOT / "artist_preference_test.jsonl"
SUMMARY = ROOT / "artist_preference_summary.json"


def prepare():
    queries = {q["playlist_id"] for q in load_split()[2] if q["split"] == "val"}
    used = set()
    def scan(x):
        if isinstance(x, dict):
            for v in x.values():
                scan(v)
        elif isinstance(x, list):
            for v in x:
                scan(v)
        elif isinstance(x, str) and x in queries:
            used.add(x)
    from experiments.dialogue.context_study import splits
    from experiments.dialogue.llm_study import split_queries
    for groups in (splits(), split_queries()):
        used.update(q["playlist_id"] for g in groups.values() for q in g)
    for p in ROOT.parent.rglob("*"):
        if p.suffix == ".jsonl":
            for row in lines(p):
                scan(row)
        elif p.suffix == ".json":
            scan(read(p))
    remaining = sorted(queries - used)
    if len(remaining) < 24:
        raise ValueError("Insufficient unused playlists")
    random.Random(3023).shuffle(remaining)
    with MANIFEST.open("x", encoding="utf8") as f:
        json.dump(dict(seed=3023, ids=remaining[:24],
                       scenario="Prefer the first seed's primary artist; simulated preference",
                       primary="NDCG@10", baseline="M7 and artist-first"), f, indent=2)


def run():
    manifest = read(MANIFEST)
    queries = {q["playlist_id"]: q for q in load_split()[2] if q["split"] == "val"}
    done = lines(ROWS)
    if [r["id"] for r in done] != manifest["ids"][:len(done)]:
        raise ValueError("Manifest changed")
    engine = MusicEngine()
    for pid in manifest["ids"][len(done):]:
        q = queries[pid]
        seeds = [engine.model.metadata(x) for x in q["seed_ids"]]
        artist = artist_names(seeds[0])[0]
        state = dict(status="ready", seed_ids=q["seed_ids"], excluded_ids=q["excluded_ids"],
                     hard_constraints={}, soft_preferences={"artists": [artist]},
                     similar_artists=[], quantity=10)
        _, pool = engine.retrieve(state)
        pool = pool[:20]
        ids = [r["track_id"] for r in pool]
        m7 = [r["track_id"] for r in diversify_artists(pool, engine.finder, state)]
        simple = sorted(ids, key=lambda x: artist not in artist_names(engine.model.metadata(x)))
        start = perf_counter()
        ranked, error = rerank(pool, state, seeds=seeds)
        ms = (perf_counter() - start)*1000
        m8 = [r["track_id"] for r in ranked]
        if any(len(set(r)) != len(r) or set(r) != set(ids) for r in (m7, simple, m8)):
            raise ValueError("Invalid ranking")
        metrics = {m: dict(ndcg10=ndcg_at_k(r, q["target_ids"], 10),
                           recall10=recall_at_k(r, q["target_ids"], 10))
                   for m, r in (("M7", m7), ("artist_first", simple), ("M8", m8))}
        with ROWS.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(id=pid, metrics=metrics, fallback=error, ms=round(ms, 1)))+"\n")
        print(pid, error, flush=True)
    rows = lines(ROWS)
    result = dict(n=len(rows), fallbacks=sum(bool(r["fallback"]) for r in rows),
                  means={m: {k: sum(r["metrics"][m][k] for r in rows)/len(rows)
                             for k in ("ndcg10", "recall10")} for m in ("M7", "artist_first", "M8")},
                  m8_minus_m7=paired([r["metrics"]["M8"]["ndcg10"] for r in rows],
                                     [r["metrics"]["M7"]["ndcg10"] for r in rows]),
                  m8_minus_artist_first=paired([r["metrics"]["M8"]["ndcg10"] for r in rows],
                                               [r["metrics"]["artist_first"]["ndcg10"] for r in rows]))
    with SUMMARY.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "run"))
    {"prepare": prepare, "run": run}[p.parse_args().action]()
