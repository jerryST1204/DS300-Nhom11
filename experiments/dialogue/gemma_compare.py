"""Compare Gemma M8 with M7 on frozen external candidate pools."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.engine import MusicEngine
from assistant.catalog_retrieval import diversify_artists
from assistant.rerank import ACTIVE_MODEL as MODEL, rerank
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
STATE = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []


def evaluate_row(row, metadata, finder, generate=None):
    base, saved_m7 = row["rankings"]["M6"], row["rankings"]["M7"]
    m7 = [r["track_id"] for r in diversify_artists([dict(track_id=x) for x in base], finder, STATE, 10)]
    if len(base) != len(set(base)) or set(base) != set(saved_m7) or set(base) & set(row["seeds"]):
        raise ValueError("Invalid frozen candidate pool")
    pool = [metadata(x) for x in base]
    seeds = [metadata(x) for x in row["seeds"]]
    start = perf_counter()
    ranked, error = rerank(pool, STATE, generate, seeds=seeds) if generate is not None else rerank(pool, STATE, seeds=seeds)
    ms = (perf_counter() - start) * 1000
    m8 = m7 if error else [r["track_id"] for r in ranked]
    if set(m8) != set(base) or len(m8) != len(base):
        raise ValueError("Invalid reranking")
    def metrics(ids):
        artists = {metadata(x)["artist"].split(", ")[0].casefold() for x in ids[:10]}
        return dict(ndcg10=ndcg_at_k(ids, row["targets"], 10), recall10=recall_at_k(ids, row["targets"], 10),
                    unique_artists=len(artists))
    return dict(id=row["id"], model=MODEL, rankings=dict(M7=m7, M8=m8), fallback=error,
                rerank_ms=round(ms, 1), metrics={"M7": metrics(m7), "M8": metrics(m8)})


def summarize(rows):
    if not rows:
        raise ValueError("No results")
    keys = ("ndcg10", "recall10", "unique_artists")
    return dict(n=len(rows), model=MODEL, fallbacks=dict(Counter(r["fallback"] for r in rows if r["fallback"])),
                rerank_p50_p95_ms=np.percentile([r["rerank_ms"] for r in rows], [50, 95]).tolist(),
                means={m: {k: float(np.mean([r["metrics"][m][k] for r in rows])) for k in keys} for m in ("M7", "M8")},
                m8_minus_m7={k: paired([r["metrics"]["M8"][k] for r in rows],
                                       [r["metrics"]["M7"][k] for r in rows]) for k in keys})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=("apple_final", "nct_v3"))
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    source = lines(ROOT / (args.source + ".jsonl"))
    dest = ROOT / ("gemma_" + args.source + ".jsonl")
    done = lines(dest)
    if not source or [r["id"] for r in done] != [r["id"] for r in source[:len(done)]] or any(r["model"] != MODEL for r in done):
        raise ValueError("Missing or changed evaluation inputs")
    if not args.score_only and len(done) < len(source):
        engine = MusicEngine()
        for row in source[len(done):]:
            result = evaluate_row(row, engine.model.metadata, engine.finder)
            with dest.open("a", encoding="utf8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(args.source, row["id"], result["fallback"], result["rerank_ms"], flush=True)
    rows = lines(dest)
    if len(rows) != len(source):
        raise ValueError("Evaluation incomplete")
    result = summarize(rows)
    dest.with_name(dest.stem + "_summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
