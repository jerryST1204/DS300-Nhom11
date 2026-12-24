"""Measure candidate coverage on the frozen external set without tuning on it."""
import json
from pathlib import Path

from experiments.dialogue.context_study import MusicEngine
from experiments.dialogue.nct_holdout import read, ROOT
from recommendation.evaluator import recall_at_k


def run():
    queries = read(ROOT / "source/nct_holdout_v3/queries.json")
    engine, rows = MusicEngine(), []
    for q in queries:
        state = dict(status="ready", seed_ids=q["seeds"], excluded_ids=q["seeds"], hard_constraints={},
                     soft_preferences={}, similar_artists=[], quantity=100)
        raw, pool = engine.retrieve(state)
        ids = [r["track_id"] for r in pool]
        target = q["targets"]
        rows.append(dict(id=q["id"], targets=len(target), recall20=recall_at_k(ids, target, 20),
                         recall100=recall_at_k(ids, target, 100),
                         hits20=len(set(ids[:20]) & set(target)), hits100=len(set(ids) & set(target))))
    summary = dict(n=len(rows), mean_recall20=sum(r["recall20"] for r in rows)/len(rows),
                   mean_recall100=sum(r["recall100"] for r in rows)/len(rows),
                   no_hits20=sum(not r["hits20"] for r in rows), no_hits100=sum(not r["hits100"] for r in rows))
    ((Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/retrieval_audit_v3.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
