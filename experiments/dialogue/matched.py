"""Matched replay. Run python -X utf8 -B -m experiments.dialogue.matched."""
import json
from time import perf_counter
import numpy as np
from experiments.dialogue.context_study import ROOT, splits, MusicEngine, artist_names, paired
from assistant.scoring import MODEL, score_pool, blend
from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k

def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]

def run():
    engine = MusicEngine()
    dest = ROOT / "matched12.jsonl"
    old = read(dest) if dest.exists() else []
    source = read(ROOT / "context_holdout_v1.jsonl")
    qs = splits()["holdout"]
    assert len(source)==len(qs)==12
    assert [x["id"] for x in old]==[q["playlist_id"] for q in qs[:len(old)]]
    with dest.open("a",encoding="utf8") as f:
        for row,q in list(zip(source,qs))[len(old):]:
            assert row["id"]==q["playlist_id"] and row["seeds"]==q["seed_ids"]
            seeds=[engine.model.metadata(x) for x in row["seeds"]]
            artist=artist_names(seeds[0])[0]
            assert artist==row["artist"]
            state=dict(status="ready",seed_ids=row["seeds"],excluded_ids=q["excluded_ids"],
                       hard_constraints={},soft_preferences={"artists":[artist]},similar_artists=[],quantity=10)
            _,pool=engine.retrieve(state)
            pool=sorted(pool,key=lambda r:r["rank"] or 101)[:20]
            ids=[r["track_id"] for r in pool]
            assert ids==row["rankings"]["M7"] and all(r["rank"] for r in pool)
            start=perf_counter()
            scores,error=score_pool(pool,state,seeds,MODEL)
            row["ms"]["M9"]=round((perf_counter()-start)*1000,1)
            row["scores"]=scores
            if error:
                row["failures"]["M9"]=error
            for name,alpha in [("M9",.75),("M9_light",.9)]:
                row["rankings"][name]=[ids[i] for i in blend([r["rank"] for r in pool],scores,alpha)]
            target=q["target_ids"]
            for name,ranking in row["rankings"].items():
                assert sorted(ranking)==sorted(ids) and not set(ranking)&set(q["excluded_ids"])
                row["metrics"][name]=dict(ndcg10=ndcg_at_k(ranking,target,10),
                    recall10=recall_at_k(ranking,target,10),hr10=hit_rate_at_k(ranking,target,10),
                    precision10=len(set(ranking[:10])&set(target))/10)
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            f.flush()
            print(row["id"],error,flush=True)
    summarize(read(dest))

def summarize(rows):
    out={}
    for name in rows[0]["metrics"]:
        current=out[name]={k:float(np.mean([r["metrics"][name][k] for r in rows]))
                            for k in rows[0]["metrics"][name]}
        key="M9" if name=="M9_light" else name
        current["fallbacks"]=sum(key in r["failures"] for r in rows)
        if key in rows[0]["ms"]:
            current["p50_p95_seconds"]=list(np.percentile([r["ms"][key]/1000 for r in rows],[50,95]))
        for ref in ("M7","M8","M9","M10","artist_first"):
            current["vs_"+ref]=paired([r["metrics"][name]["ndcg10"] for r in rows],
                                      [r["metrics"][ref]["ndcg10"] for r in rows],3013)
    (ROOT/"matched12_summary.json").write_text(json.dumps(out,indent=2),encoding="utf8")

if __name__=="__main__":
    run()
