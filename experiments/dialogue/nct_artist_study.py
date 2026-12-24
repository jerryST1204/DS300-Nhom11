"""Separate simulated artist-preference condition on the frozen external queries."""
import json
from pathlib import Path
from time import perf_counter

from recommendation.evaluator import ndcg_at_k, recall_at_k
from experiments.dialogue.context_study import MusicEngine, artist_names, paired
from experiments.dialogue.nct_holdout import OUT, read, lines, append
from assistant.rerank import rerank

DEST = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nct_artist.jsonl"


def run():
    queries = read(OUT / "queries.json")
    old = lines(DEST)
    if [r["id"] for r in old] != [q["id"] for q in queries[:len(old)]]:
        raise ValueError("Evaluation manifest changed")
    engine = MusicEngine()
    for q in queries[len(old):]:
        artist = artist_names(engine.model.metadata(q["seeds"][0]))[0]
        state = dict(status="ready", seed_ids=q["seeds"], excluded_ids=q["seeds"], hard_constraints={},
                     soft_preferences={"artists": [artist]}, similar_artists=[], quantity=10)
        _, pool = engine.retrieve(state)
        pool = pool[:20]
        start = perf_counter()
        ranked, error = rerank(pool, state)
        ranks = dict(M7=[r["track_id"] for r in pool], M8=[r["track_id"] for r in ranked])
        metrics = {m: dict(ndcg10=ndcg_at_k(ids, q["targets"], 10),
                           recall10=recall_at_k(ids, q["targets"], 10)) for m, ids in ranks.items()}
        append(DEST, dict(id=q["id"], artist=artist, ranks=ranks, metrics=metrics, fallback=error,
                          ms=round((perf_counter()-start)*1000, 1)))
        print(q["id"], error, flush=True)
    rows = lines(DEST)
    summary = dict(n=len(rows), fallbacks=sum(bool(r["fallback"]) for r in rows))
    for metric in ("ndcg10", "recall10"):
        a, b = ([r["metrics"][m][metric] for r in rows] for m in ("M8", "M7"))
        summary[metric] = dict(M8=sum(a)/len(a), M7=sum(b)/len(b), difference=paired(a, b))
    DEST.with_name("nct_artist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
