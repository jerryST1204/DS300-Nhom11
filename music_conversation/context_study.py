"""Compare context-aware constrained reranking on fresh playlist proxies."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from load_data import load_split
from music_conversation.experimental_engine import MusicEngine
from music_conversation.context_rerank import contextual_rerank
from music_conversation.rerank import rerank
from music_conversation.llm_study import split_queries as prior_split
from music_conversation.relevance import artist_names
from music_conversation.score_relevance import paired
from music_recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k

ROOT = Path(__file__).parent / "results/evaluation"


def splits():
    used = {q["playlist_id"] for group in prior_split().values() for q in group}
    from music_conversation.hybrid_study import splits as hybrid_splits
    from music_conversation.relevance import sample
    from music_conversation.phase9 import queries
    used.update(q["playlist_id"] for q in [*sample(), *queries("holdout"),
                *(q for group in hybrid_splits().values() for q in group)])
    rows = sorted((q for q in load_split()[2] if q["split"] == "val" and
                   q["playlist_id"] not in used), key=lambda q:q["playlist_id"])
    random.Random(3012).shuffle(rows)
    return dict(dev=rows[:6], validation=rows[6:12], holdout=rows[12:24])


def run(split):
    qs = splits()[split]
    path = ROOT / ("context_" + split + "_v1.jsonl")
    old = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    assert [r["id"] for r in old] == [q["playlist_id"] for q in qs[:len(old)]]
    engine = MusicEngine()
    with path.open("a", encoding="utf8") as f:
        for q in qs[len(old):]:
            seeds = [engine.model.metadata(x) for x in q["seed_ids"]]
            artist = artist_names(seeds[0])[0]
            state = dict(status="ready", seed_ids=q["seed_ids"], excluded_ids=q["excluded_ids"],
                         hard_constraints={}, soft_preferences={"artists":[artist]},
                         similar_artists=[], quantity=10)
            _, pool = engine.retrieve(state)
            pool = sorted(pool, key=lambda r:r["rank"] or 101)[:20]
            ids = [r["track_id"] for r in pool]
            assert len(set(ids)) == 20 and not set(ids) & set(q["excluded_ids"])
            ranks = dict(M7=ids)
            ranks["artist_first"] = sorted(ids, key=lambda x: artist not in artist_names(pool[ids.index(x)]))
            failures, times = {}, {}
            for method in ("M8", "M10"):
                start = perf_counter()
                ordered, error = (rerank(pool, state) if method == "M8"
                                  else contextual_rerank(pool, state, seeds))
                ranks[method] = [r["track_id"] for r in ordered]
                times[method] = round((perf_counter()-start)*1000, 1)
                if error:
                    failures[method] = error
            target = q["target_ids"]
            metrics = {m:dict(ndcg10=ndcg_at_k(r, target, 10), recall10=recall_at_k(r, target, 10),
                              hr10=hit_rate_at_k(r, target, 10),
                              precision10=len(set(r[:10]) & set(target))/10) for m,r in ranks.items()}
            row = dict(id=q["playlist_id"], seeds=q["seed_ids"], artist=artist, rankings=ranks,
                       metrics=metrics, failures=failures, ms=times)
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
            f.flush()
            print(split, len(old)+1, failures, flush=True)
            old.append(row)


def score(split):
    name = "context_" + split + "_v1"
    rows = [json.loads(s) for s in (ROOT/(name+".jsonl")).read_text(encoding="utf8").splitlines()]
    out = {}
    for method in rows[0]["metrics"]:
        out[method] = {k:sum(r["metrics"][method][k] for r in rows)/len(rows)
                       for k in rows[0]["metrics"][method]}
        out[method]["minus_M7"] = paired([r["metrics"][method]["ndcg10"] for r in rows],
                                          [r["metrics"]["M7"]["ndcg10"] for r in rows], 3012)
        out[method]["fallbacks"] = sum(method in r["failures"] for r in rows)
    with (ROOT/(name+"_summary.json")).open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=("dev","validation","holdout","score"))
    p.add_argument("--split", choices=("dev","validation","holdout"))
    a=p.parse_args()
    if a.action == "score":
        if not a.split:
            p.error("--split is required")
        score(a.split)
    else:
        run(a.action)

