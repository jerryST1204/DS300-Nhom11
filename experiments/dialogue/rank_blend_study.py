"""Tune rank fusion on exposed NCT data; evaluate once on unused RECOMMENDATION playlists."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from load_data import load_split
from recommendation.evaluator import ndcg_at_k
from assistant.catalog_retrieval import diversify_artists
from assistant.engine import MusicEngine
from experiments.dialogue.nct_holdout import lines, read
from assistant.rerank import rerank
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
MANIFEST = ROOT / "rank_blend_manifest.json"
RESULT = ROOT / "rank_blend_results.json"
WEIGHTS = (0.1, 0.25, 0.5, 0.75, 1.0)


def blend(m7, m8, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be in [0, 1]")
    if len(set(m7)) != len(m7) or set(m7) != set(m8) or len(m7) != len(m8):
        raise ValueError("Rankings must be permutations of the same candidates")
    ranks = {x: i for i, x in enumerate(m8)}
    return sorted(m7, key=lambda x: (1-weight)*m7.index(x) + weight*ranks[x])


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
    for p in ROOT.rglob("*"):
        if p.suffix == ".jsonl":
            for row in lines(p):
                scan(row)
        elif p.suffix == ".json":
            scan(read(p))
    remaining = sorted(queries - used)
    random.Random(3022).shuffle(remaining)
    if len(remaining) < 24:
        raise ValueError("Insufficient unused playlists")
    with MANIFEST.open("x", encoding="utf8") as f:
        json.dump(dict(seed=3022, test=remaining[:24], weights=WEIGHTS,
                       selection="Best nonzero weight on exposed NCT V3, ties prefer smaller"), f, indent=2)


def run():
    manifest = read(MANIFEST)
    engine = MusicEngine()
    state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
    seeds = {r["id"]: r["ranking"] for r in lines(ROOT / "seed_rerank_v3.jsonl")}
    dev = []
    for r in lines(ROOT / "nct_v3.jsonl"):
        m7 = [x["track_id"] for x in diversify_artists(
            [dict(track_id=x) for x in r["rankings"]["M6"]], engine.finder, state)]
        dev.append({str(w): ndcg_at_k(blend(m7, seeds[r["id"]], w), r["targets"], 10)
                    for w in manifest["weights"]})
    means = {str(w): sum(r[str(w)] for r in dev)/len(dev) for w in manifest["weights"]}
    weight = max(manifest["weights"], key=lambda w: (means[str(w)], -w))
    queries = {q["playlist_id"]: q for q in load_split()[2] if q["split"] == "val"}
    dest = ROOT / "rank_blend_test.jsonl"
    done = lines(dest)
    if [r["id"] for r in done] != manifest["test"][:len(done)]:
        raise ValueError("Test manifest changed")
    for pid in manifest["test"][len(done):]:
        q = queries[pid]
        st = dict(status="ready", seed_ids=q["seed_ids"], excluded_ids=q["excluded_ids"],
                  hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=10)
        _, pool = engine.retrieve(st)
        pool = pool[:20]
        m7 = [r["track_id"] for r in diversify_artists(pool, engine.finder, st)]
        start = perf_counter()
        ranked, error = rerank(pool, st, seeds=[engine.model.metadata(x) for x in q["seed_ids"]])
        ms = (perf_counter()-start)*1000
        m8 = [r["track_id"] for r in ranked]
        mixed = blend(m7, m8, weight)
        metrics = {name: ndcg_at_k(ids, q["target_ids"], 10)
                   for name, ids in (("M7", m7), ("M8", m8), ("blend", mixed))}
        with dest.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(id=pid, metrics=metrics, fallback=error, ms=round(ms, 1)))+"\n")
        print(pid, error, flush=True)
    rows = lines(dest)
    result = dict(weight=weight, dev_n=len(dev), dev_means=means, test_n=len(rows),
                  test_means={m: sum(r["metrics"][m] for r in rows)/len(rows) for m in ("M7", "M8", "blend")},
                  blend_minus_M7=paired([r["metrics"]["blend"] for r in rows], [r["metrics"]["M7"] for r in rows]),
                  m8_minus_M7=paired([r["metrics"]["M8"] for r in rows], [r["metrics"]["M7"] for r in rows]),
                  fallbacks=sum(bool(r["fallback"]) for r in rows))
    with RESULT.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "run"))
    {"prepare": prepare, "run": run}[p.parse_args().action]()
