"""Lock selection on development data, then assess paired playlist rankings."""
import json
from collections import Counter
import sys
import numpy as np
from music_recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from music_conversation.phase9 import queries, GRID
from music_conversation.relevance import ROOT
from music_conversation.score_relevance import paired
from music_conversation.scoring import MODELS, blend


def read_rows(folder, split, label, qs):
    rows = [json.loads(s) for s in (folder / f"{split}_{label}.jsonl").read_text(encoding="utf8").splitlines()]
    for q, r in zip(qs, rows, strict=True):
        assert r["id"] == q["playlist_id"] and r["seeds"] == q["seed_ids"]
        assert len(r["pool"]) == len(set(r["pool"])) == 20
        assert set(r["pool"]).isdisjoint(q["excluded_ids"]) and set(r["same"]) <= set(r["pool"])
        assert sorted(set(r["ranks"])) == r["ranks"] and len(r["ranks"]) == 20
        if label == "m8":
            assert sorted(r["m8"]) == sorted(r["pool"])
            assert not r["fallback"] or r["m8"] == r["pool"]
        else:
            assert r["model"] == MODELS[int(label == "large")]
            assert (r["scores"] is None) == bool(r["fallback"])
            if not r["fallback"]:
                assert len(r["scores"]) == 20 and all(type(x) == int and 0 <= x <= 9 for x in r["scores"])
    return rows


def ranked(row, alpha):
    return [row["pool"][i] for i in blend(row["ranks"], row["scores"], alpha)]


def study(folder, split):
    qs = queries(split)
    labels = ["small", "large"]
    batches = {k: read_rows(folder, split, k, qs) for k in labels + (["m8"] if split == "holdout" else [])}
    info = {}
    for k, rows in batches.items():
        assert all(all(r[f] == base[f] for f in ("pool","ranks","artist","same"))
                   for r,base in zip(rows,batches["small"],strict=True))
        info[k] = dict(errors=dict(Counter(r["fallback"] for r in rows if r["fallback"])),
                       p50_p95_ms=np.percentile([r["ms"] for r in rows], [50,95]).tolist())
        if k != "m8":
            info[k]["all_tied"] = sum(r["scores"] is not None and len(set(r["scores"])) == 1 for r in rows)
            info[k]["changed_orders_at_half"] = sum(ranked(r,.5) != r["pool"] for r in rows)
    if split == "dev":
        grid = []
        for label in labels:
            for alpha in GRID:
                values = [ndcg_at_k(ranked(r,alpha), q["target_ids"],10)
                          for r,q in zip(batches[label],qs,strict=True)]
                grid.append(dict(label=label, alpha=alpha, ndcg10=float(np.mean(values))))
        choice = max(grid, key=lambda r:(r["ndcg10"],r["alpha"],r["label"]=="small"))
        return dict(n=len(qs), runs=info, grid=grid, choice=choice)
    selection = json.loads((folder/"selection.json").read_text(encoding="utf8"))
    assert selection == study(folder,"dev")
    selected = selection["choice"]
    assert not {q["playlist_id"] for q in qs} & {q["playlist_id"] for q in queries("dev")}
    data = []
    for i,q in enumerate(qs):
        r = batches["small"][i]
        same, targets = set(r["same"]), q["target_ids"]
        rankings = dict(M7=r["pool"], M8=batches["m8"][i]["m8"],
                        artist_first=sorted(r["pool"],key=lambda x:x not in same),
                        small_half=ranked(r,.5), large_half=ranked(batches["large"][i],.5),
                        selected=ranked(batches[selected["label"]][i],selected["alpha"]))
        data.append(dict(id=r["id"], metrics={name:dict(
            ndcg10=ndcg_at_k(ids,targets,10), recall10=recall_at_k(ids,targets,10),
            hr10=hit_rate_at_k(ids,targets,10), artist_hits=len(same.intersection(ids[:10])))
            for name,ids in rankings.items()}))
    def vals(k, metric="ndcg10"):
        return [d["metrics"][k][metric] for d in data]
    summary = {k:{m:float(np.mean(vals(k,m))) for m in metrics} for k,metrics in data[0]["metrics"].items()}
    return dict(n=len(qs), choice=selected, runs=info, summary=summary,
                differences={k+"_minus_"+ref:paired(vals(k),vals(ref))
                    for k,ref in [("selected","M7"),("selected","M8"),("selected","artist_first"),
                                  ("large_half","small_half"),("small_half","M7"),("large_half","M7")]},
                playlists=data)


if __name__ == "__main__":
    split, name = sys.argv[1:]
    if not __debug__ or not name.isidentifier():
        raise ValueError("Invalid run")
    folder = ROOT/name
    result = study(folder,split)
    path = folder/("selection.json" if split=="dev" else "summary.json")
    if path.exists():
        assert result == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result, indent=2,allow_nan=False), encoding="utf8")
    print({k:v for k,v in result.items() if k!="playlists"})
