"""Measure M7 mood and diversity on the same external candidate pools."""
import json
import argparse
from pathlib import Path

from recommendation.evaluator import ndcg_at_k
from assistant.catalog_retrieval import diversify_artists, preference
from experiments.dialogue.context_study import MusicEngine
from experiments.dialogue.nct_evaluate import DEST
from experiments.dialogue.nct_holdout import lines
from assistant.score_relevance import paired


def run(external_v3=False):
    engine = MusicEngine()
    rows = []
    source = DEST.with_name("nct_v3.jsonl") if external_v3 else DEST
    for q in lines(source):
        pool = [engine.model.metadata(x) for x in q["rankings"]["M6"]]
        for row, code in zip(pool, q["rankings"]["M6"]):
            row["rank"] = q["rankings"]["M6"].index(code) + 1
        state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
        for mood in ("none", "sad", "relaxing", "energetic"):
            state["soft_preferences"] = {} if mood == "none" else {"mood": [mood]}
            scored = []
            for r in pool:
                data = engine.finder.rows[engine.finder.lookup[r["track_id"]]]
                value, _ = preference(data, state)
                scored.append((.65 * value + .35 / (1 + r["rank"]), r))
            ranked = [r for _, r in sorted(scored, key=lambda x: -x[0])]
            diverse = diversify_artists(ranked, engine.finder, state, 10)
            def metrics(items):
                ids = [r["track_id"] for r in items]
                data = [engine.finder.rows[engine.finder.lookup[x]] for x in ids[:10]]
                return dict(ndcg10=ndcg_at_k(ids, q["targets"], 10),
                            artists=len({r["artist"].split(", ")[0] for r in data}),
                            known_mood=sum(bool(r["mood"]) for r in data),
                            matches=sum(r["mood"] == mood for r in data) if mood != "none" else 0)
            rows.append(dict(id=q["id"], mood=mood, before=metrics(pool),
                             preference=metrics(ranked), diverse=metrics(diverse)))
    out = {}
    for mood in ("none", "sad", "relaxing", "energetic"):
        subset = [r for r in rows if r["mood"] == mood]
        out[mood] = {method: {k: sum(r[method][k] for r in subset) / len(subset)
                              for k in subset[0][method]} for method in ("before", "preference", "diverse")}
        out[mood]["diverse_minus_before_ndcg"] = paired([r["diverse"]["ndcg10"] for r in subset],
                                                       [r["before"]["ndcg10"] for r in subset])
    path = (Path(__file__).resolve().parents[2] / "assistant") / ("results/evaluation/m7_ablation_v3.json" if external_v3
                                    else "results/evaluation/m7_ablation.json")
    path.write_text(json.dumps(dict(rows=rows, summary=out), indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-v3", action="store_true")
    run(parser.parse_args().external_v3)
