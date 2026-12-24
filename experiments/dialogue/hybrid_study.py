"""Evaluate fixed the dialogue layer configurations on disjoint playlist validation samples."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from load_data import load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.engine import MusicEngine
from experiments.dialogue.rerank_study import queries as old_queries
from assistant.relevance import sample as old_sample, artist_names
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"


def splits():
    excluded = {q["playlist_id"] for q in old_sample() + old_queries("holdout")}
    rows = sorted((q for q in load_split()[2] if q["split"] == "val" and
                   q["playlist_id"] not in excluded), key=lambda q: q["playlist_id"])
    random.Random(3010).shuffle(rows)
    return dict(dev=rows[:20], validation=rows[20:40], holdout=rows[40:70])


def collect(split, dest, semantic=False):
    if dest.exists():
        raise ValueError("Choose a new run name")
    engine = MusicEngine(hybrid=True)
    qs = splits()[split]
    with dest.open("x", encoding="utf8") as f:
        for i, q in enumerate(qs):
            seeds = q["seed_ids"]
            artist = artist_names(engine.model.metadata(seeds[0]))[0]
            state = dict(status="ready", seed_ids=seeds, excluded_ids=q["excluded_ids"],
                         quantity=10, hard_constraints={}, soft_preferences={"artists":[artist]},
                         similar_artists=[])
            query = "Ưu tiên nhạc của " + artist
            raw, _ = engine.retrieve(state)
            methods = {"M7": [r["track_id"] for r in raw[:20]]}
            times, failures = {}, {}
            for name, metadata, pref, sem in (
                ("fusion_no_metadata", False, True, False),
                ("fusion_no_preference", True, False, False),
                ("hybrid", True, True, False),
                *([("hybrid_semantic", True, True, True)] if semantic else [])):
                if sem and i >= (5 if split == "dev" else 10):
                    continue
                t = perf_counter()
                rows, _, error = engine.hybrid_retrieve(state, query, semantic=sem,
                                                         metadata=metadata, preferences=pref)
                times[name] = round((perf_counter()-t)*1000, 2)
                if error:
                    failures[name] = error
                methods[name] = [r["track_id"] for r in rows]
            # Targets are accessed only after all rankings have been produced.
            targets = q["target_ids"]
            metrics = {}
            for name, ids in methods.items():
                assert len(ids) == len(set(ids)) and set(ids) <= engine.model.catalog
                assert not set(ids) & set(q["excluded_ids"])
                top = ids[:10]
                genres = set().union(*(engine.finder.rows[engine.finder.lookup[x]]["genres"] for x in top))
                metrics[name] = dict(ndcg10=ndcg_at_k(ids, targets, 10),
                    recall10=recall_at_k(ids, targets, 10), hr10=hit_rate_at_k(ids, targets, 10),
                    precision10=len(set(top)&set(targets))/10, genre_count=len(genres))
            row = dict(id=q["playlist_id"], seeds=seeds, artist=artist, rankings=methods,
                       metrics=metrics, ms=times, failures=failures)
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
            f.flush()
            print(split, i+1, flush=True)


def summarize(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    names = sorted({name for r in rows for name in r["metrics"]})
    out = {}
    for name in names:
        subset = [r for r in rows if name in r["metrics"]]
        metrics = {k:sum(r["metrics"][name][k] for r in subset)/len(subset)
                   for k in subset[0]["metrics"][name]}
        metrics["n"] = len(subset)
        metrics["coverage_tracks"] = len({x for r in subset for x in r["rankings"][name][:10]})
        metrics["minus_M7_ndcg10"] = paired([r["metrics"][name]["ndcg10"] for r in subset],
                                            [r["metrics"]["M7"]["ndcg10"] for r in subset], seed=3010)
        metrics["fallbacks"] = sum(name in r["failures"] for r in subset)
        out[name] = metrics
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev","validation","holdout","score"))
    p.add_argument("name")
    p.add_argument("--semantic", action="store_true")
    a = p.parse_args()
    if not a.name.isidentifier():
        raise ValueError("Use a new simple run name")
    ROOT.mkdir(exist_ok=True)
    path = ROOT / (a.name+".jsonl")
    if a.split == "score":
        result = summarize(path)
        with (ROOT/(a.name+"_summary.json")).open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, indent=2))
    else:
        collect(a.split, path, a.semantic)


if __name__ == "__main__":
    main()

