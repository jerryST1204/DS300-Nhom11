"""Paired cross-platform evaluation. Freeze queries before running inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.catalog_retrieval import diversify_artists
from experiments.dialogue.context_study import MusicEngine, artist_names, paired
from experiments.dialogue.nct_holdout import OUT, read, append
from assistant.rerank import rerank

DEST = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nct_external.jsonl"


def run(limit):
    queries = read(OUT / "queries.json")
    if limit:
        queries = queries[:limit]
    old = [json.loads(s) for s in DEST.read_text(encoding="utf8").splitlines()] if DEST.exists() else []
    if [r["id"] for r in old] != [q["id"] for q in queries[:len(old)]]:
        raise ValueError("Evaluation manifest changed")
    engine = MusicEngine()
    for q in queries[len(old):]:
        seed_rows = [engine.model.metadata(x) for x in q["seeds"]]
        artist = artist_names(seed_rows[0])[0]
        state = dict(status="ready", seed_ids=q["seeds"], excluded_ids=q["seeds"],
                     hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=10)
        _, pool = engine.retrieve(state)
        pool = pool[:20]
        base = [r["track_id"] for r in pool]
        if len(base) != len(set(base)) or set(base) & set(q["seeds"]):
            raise ValueError("Invalid candidate pool")
        diverse = diversify_artists(pool, engine.finder, state, 10)
        start = perf_counter()
        ranked, error = rerank(pool, state)
        elapsed = (perf_counter() - start) * 1000
        rankings = dict(M6=base, M7=[r["track_id"] for r in diverse], M8=[r["track_id"] for r in ranked])
        target = q["targets"]
        metrics = {}
        for name, ids in rankings.items():
            artists = [artist_names(engine.model.metadata(x))[0] for x in ids[:10]]
            metrics[name] = dict(ndcg10=ndcg_at_k(ids, target, 10), recall10=recall_at_k(ids, target, 10),
                                 hit10=hit_rate_at_k(ids, target, 10), unique_artists=len(set(artists)))
        append(DEST, dict(id=q["id"], seeds=q["seeds"], targets=target, rankings=rankings,
                          metrics=metrics, fallback=error, rerank_ms=round(elapsed, 1),
                          artist=artist, target_in_pool=len(set(base) & set(target))))
        print(q["id"], error, flush=True)


def score():
    rows = [json.loads(s) for s in DEST.read_text(encoding="utf8").splitlines()]
    if not rows:
        raise ValueError("No evaluated playlists")
    out = dict(n=len(rows), fallbacks=dict(Counter(r["fallback"] for r in rows if r["fallback"])),
               no_target_in_pool=sum(r["target_in_pool"] == 0 for r in rows),
               rerank_p50_p95_ms=np.percentile([r["rerank_ms"] for r in rows], [50, 95]).tolist())
    for name in ("M6", "M7", "M8"):
        out[name] = {k: float(np.mean([r["metrics"][name][k] for r in rows])) for k in rows[0]["metrics"][name]}
    for a, b in (("M7", "M6"), ("M8", "M7")):
        out[a + "_minus_" + b] = {k: paired([r["metrics"][a][k] for r in rows],
                                           [r["metrics"][b][k] for r in rows]) for k in out[a]}
    path = DEST.with_name(DEST.stem + "_summary.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "score"))
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.action == "run":
        run(args.limit)
    else:
        score()
