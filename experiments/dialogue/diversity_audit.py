"""Compare conservative diversification against the saved M6 and M7 rankings."""
import argparse
import json
from pathlib import Path

from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.catalog_retrieval import diversify_artists
from experiments.dialogue.context_study import MusicEngine, paired
from experiments.dialogue.nct_holdout import lines

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"


def legacy(rows, finder, limit=10):
    counts, chosen, deferred = {}, [], []
    for row in rows:
        artist = finder.rows[finder.lookup[row["track_id"]]]["artist"].split(", ")[0].casefold()
        if counts.get(artist, 0) >= 3:
            deferred.append(row)
        else:
            chosen.append(row)
            counts[artist] = counts.get(artist, 0) + 1
        if len(chosen) == limit:
            return chosen + deferred + [r for r in rows if r not in chosen and r not in deferred]
    return chosen + deferred


def run(confirm=False):
    source = ROOT / ("nct_confirm.jsonl" if confirm else "nct_v3.jsonl")
    engine, rows = MusicEngine(), []
    state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
    for r in lines(source):
        ranks = dict(r["rankings"])
        pool = [dict(track_id=x) for x in ranks["M6"]]
        ranks["M7_legacy"] = [x["track_id"] for x in legacy(pool, engine.finder)]
        ranks["M7_conservative"] = [x["track_id"] for x in diversify_artists(pool, engine.finder, state, 10)]
        metrics = {}
        for name, ids in ranks.items():
            artists = [engine.finder.rows[engine.finder.lookup[x]]["artist"].split(", ")[0] for x in ids[:10]]
            metrics[name] = dict(ndcg10=ndcg_at_k(ids, r["targets"], 10),
                                 recall10=recall_at_k(ids, r["targets"], 10), unique_artists=len(set(artists)))
        rows.append(dict(id=r["id"], metrics=metrics))
    if not rows:
        raise ValueError("No saved evaluation")
    summary = dict(n=len(rows), methods={m: {k: sum(r["metrics"][m][k] for r in rows)/len(rows)
                           for k in rows[0]["metrics"][m]} for m in rows[0]["metrics"]})
    for base in ("M6", "M7_legacy"):
        summary["conservative_minus_" + base] = {k: paired([r["metrics"]["M7_conservative"][k] for r in rows],
                                                       [r["metrics"][base][k] for r in rows])
                                               for k in rows[0]["metrics"][base]}
    dest = ROOT / ("diversity_confirm.json" if confirm else "diversity_v3.json")
    dest.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    run(p.parse_args().confirm)
