"""Compare seed-aware M8 with saved M8 on identical external candidate pools."""
import json
from pathlib import Path
from time import perf_counter

from recommendation.evaluator import ndcg_at_k, recall_at_k
from experiments.dialogue.context_study import MusicEngine, paired
from experiments.dialogue.nct_holdout import lines, append
from assistant.rerank import rerank

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
DEST = ROOT / "seed_rerank_v3.jsonl"


def run(confirm=False):
    source_path = ROOT / ("nct_confirm.jsonl" if confirm else "nct_v3.jsonl")
    dest = ROOT / "seed_rerank_confirm.jsonl" if confirm else DEST
    source, done = lines(source_path), lines(dest)
    if not source:
        raise ValueError("Run the external evaluation first")
    if [r["id"] for r in done] != [r["id"] for r in source[:len(done)]]:
        raise ValueError("Source changed")
    engine = MusicEngine()
    for r in source[len(done):]:
        pool = [engine.model.metadata(x) for x in r["rankings"]["M6"]]
        seeds = [engine.model.metadata(x) for x in r["seeds"]]
        state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
        start = perf_counter()
        ranked, error = rerank(pool, state, seeds=seeds)
        ids = [x["track_id"] for x in ranked]
        metrics = dict(ndcg10=ndcg_at_k(ids, r["targets"], 10), recall10=recall_at_k(ids, r["targets"], 10))
        append(dest, dict(id=r["id"], ranking=ids, metrics=metrics, fallback=error,
                          ms=round((perf_counter()-start)*1000, 1)))
        print(r["id"], error, flush=True)
    rows = lines(dest)
    summary = dict(n=len(rows), fallbacks=sum(bool(r["fallback"]) for r in rows))
    for metric in ("ndcg10", "recall10"):
        a = [r["metrics"][metric] for r in rows]
        b = [r["metrics"]["M8"][metric] for r in source]
        summary[metric] = dict(seed_aware=sum(a)/len(a), original=sum(b)/len(b), difference=paired(a, b))
    dest.with_name(dest.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true")
    run(parser.parse_args().confirm)
