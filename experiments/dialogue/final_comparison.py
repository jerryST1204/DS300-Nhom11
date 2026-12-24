"""Compare final M7 and seed-aware M8 using saved rankings on V3."""
import json
from pathlib import Path

from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.catalog_retrieval import diversify_artists
from experiments.dialogue.context_study import MusicEngine, paired
from experiments.dialogue.nct_holdout import lines

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"


def run():
    source = lines(ROOT / "nct_v3.jsonl")
    seed = {r["id"]: r for r in lines(ROOT / "seed_rerank_v3.jsonl")}
    if not source or set(seed) != {r["id"] for r in source}:
        raise ValueError("Incomplete paired results")
    engine = MusicEngine()
    state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
    rows = []
    for r in source:
        pool = [dict(track_id=x) for x in r["rankings"]["M6"]]
        m7 = [x["track_id"] for x in diversify_artists(pool, engine.finder, state, 10)]
        trial = seed[r["id"]]
        ranks = dict(M6=r["rankings"]["M6"], M7=m7, M8=m7 if trial["fallback"] else trial["ranking"])
        metrics = {}
        for name, ids in ranks.items():
            artists = {engine.finder.rows[engine.finder.lookup[x]]["artist"].split(", ")[0] for x in ids[:10]}
            metrics[name] = dict(ndcg10=ndcg_at_k(ids, r["targets"], 10), recall10=recall_at_k(ids, r["targets"], 10),
                                 unique_artists=len(artists))
        rows.append(dict(id=r["id"], metrics=metrics))
    summary = dict(n=len(rows), methods={m: {k: sum(r["metrics"][m][k] for r in rows)/len(rows)
                                            for k in rows[0]["metrics"][m]} for m in ("M6", "M7", "M8")})
    for a, b in (("M7", "M6"), ("M8", "M7")):
        summary[a + "_minus_" + b] = {k: paired([r["metrics"][a][k] for r in rows],
                                               [r["metrics"][b][k] for r in rows])
                                      for k in rows[0]["metrics"][a]}
    (ROOT / "final_comparison.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
