"""Separate LLM ordering from the effect of artist diversification on saved pools."""
import json
from pathlib import Path

from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.catalog_retrieval import diversify_artists
from experiments.dialogue.context_study import MusicEngine, paired
from experiments.dialogue.nct_holdout import lines


def run():
    root = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
    source = lines(root / "nct_v3.jsonl")
    if not source:
        raise ValueError("Run the external evaluation first")
    engine, rows = MusicEngine(), []
    state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
    for r in source:
        ranks = dict(r["rankings"])
        for name in ("M6", "M8"):
            pool = [dict(track_id=x) for x in ranks[name]]
            ranks[name + "_diverse"] = [x["track_id"] for x in diversify_artists(pool, engine.finder, state, 10)]
        # Saved M7 used the earlier unrestricted diversification rule.
        rows.append(dict(id=r["id"], metrics={m: dict(ndcg10=ndcg_at_k(ids, r["targets"], 10),
                                                    recall10=recall_at_k(ids, r["targets"], 10))
                                              for m, ids in ranks.items()}))
    methods = ("M6", "M7", "M8", "M8_diverse")
    summary = {m: {k: sum(r["metrics"][m][k] for r in rows)/len(rows) for k in ("ndcg10", "recall10")}
               for m in methods}
    for a, b in (("M8", "M6"), ("M8_diverse", "M7")):
        summary[a + "_minus_" + b] = {k: paired([r["metrics"][a][k] for r in rows],
                                                [r["metrics"][b][k] for r in rows])
                                      for k in ("ndcg10", "recall10")}
    (root / "rerank_audit_v3.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
