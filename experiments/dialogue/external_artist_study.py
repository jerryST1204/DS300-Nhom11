"""Compare artist preference ranking on frozen Apple playlist queries."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.engine import MusicEngine
from experiments.dialogue.nct_holdout import ROOT, lines, read
from assistant.relevance import artist_names
from assistant.rerank import rerank
from assistant.score_relevance import paired

OUT = ROOT / "assistant/results/evaluation/external_artist.jsonl"
SUMMARY = OUT.with_name("external_artist_summary.json")


def run(repeat=False):
    out = OUT.with_name("external_artist_repeat.jsonl") if repeat else OUT
    summary = SUMMARY.with_name("external_artist_repeat_summary.json") if repeat else SUMMARY
    queries = read(ROOT / "source/apple_holdout/queries.json")
    done = lines(out)
    if [r["id"] for r in done] != [q["id"] for q in queries[:len(done)]]:
        raise ValueError("Frozen query order changed")
    engine = MusicEngine()
    for q in queries[len(done):]:
        seeds = [engine.model.metadata(x) for x in q["seeds"]]
        artist = artist_names(seeds[0])[0]
        state = dict(status="ready", seed_ids=q["seeds"], excluded_ids=q["seeds"],
                     hard_constraints={}, soft_preferences={"artists": [artist]},
                     similar_artists=[], quantity=10)
        _, pool = engine.retrieve(state)
        pool = pool[:20]
        base = [r["track_id"] for r in pool]
        if len(base) != len(set(base)) or set(base) & set(q["seeds"]):
            raise ValueError("Invalid candidates")
        simple = [r["track_id"] for r in sorted(pool, key=lambda r: artist not in artist_names(r))]
        start = perf_counter()
        ranked, error = rerank(pool, state, seeds=seeds)
        ms = (perf_counter() - start) * 1000
        m8 = [r["track_id"] for r in ranked]
        if len(m8) != len(base) or set(m8) != set(base):
            raise ValueError("Invalid reranking")
        metrics = {name: dict(ndcg10=ndcg_at_k(ids, q["targets"], 10),
                              recall10=recall_at_k(ids, q["targets"], 10))
                   for name, ids in (("M7", base), ("artist_first", simple), ("M8", m8))}
        with out.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(id=q["id"], metrics=metrics, fallback=error, ms=round(ms, 1),
                                    rankings=dict(M7=base, artist_first=simple, M8=m8)))+"\n")
        print(q["id"], error, flush=True)
    rows = lines(out)
    result = dict(n=len(rows), fallbacks=sum(bool(r["fallback"]) for r in rows),
                  means={m: {k: sum(r["metrics"][m][k] for r in rows)/len(rows)
                             for k in ("ndcg10", "recall10")} for m in ("M7", "artist_first", "M8")},
                  m8_minus_m7=paired([r["metrics"]["M8"]["ndcg10"] for r in rows],
                                     [r["metrics"]["M7"]["ndcg10"] for r in rows]),
                  m8_minus_artist_first=paired([r["metrics"]["M8"]["ndcg10"] for r in rows],
                                              [r["metrics"]["artist_first"]["ndcg10"] for r in rows]))
    summary.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    run(parser.parse_args().repeat)
