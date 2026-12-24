"""Final locked evaluation of VieMuse 28k (Content L=0/A=0, Two-Tower 80/10/10, RRF k=10, MMR λ=0.9) vs V7."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from assistant.score_relevance import paired
from load_data import load_catalog, load_split, song_index
from recommendation.evaluator import hit_rate_at_k, ndcg_at_k, recall_at_k
from recommendation.recommender import MusicRecommender
from scripts.benchmark_fresh_28k import load_fresh_observations


OUT = Path("reports/full_28k")


def evaluate_queries(old, new, mmr, queries, allowed):
    scores = {"V7": [], "VieMuse 28k": []}
    ilds = {"V7": [], "VieMuse 28k": []}
    seen = {"V7": set(), "VieMuse 28k": set()}
    for q in queries:
        s = q["seed_ids"]
        y = set(q["target_ids"])
        for name, fn in (("V7", old.rank), ("VieMuse 28k", new.rank)):
            ranked = [t for t, _ in fn(s)]
            assert len(set(ranked)) == 100 and set(ranked) <= allowed and not (set(ranked) & set(s))
            seen[name].update(ranked)
            ilds[name].append(mmr.diversity_at_10(ranked))
            scores[name].append([
                ndcg_at_k(ranked, y, 10),
                recall_at_k(ranked, y, 100),
                hit_rate_at_k(ranked, y, 10),
            ])
    a = np.array(scores["V7"])
    b = np.array(scores["VieMuse 28k"])
    return {
        "queries": len(queries),
        "metrics": {
            name: {
                **dict(zip(("ndcg10", "recall100", "hit10"), arr.mean(0).tolist())),
                "ild10": float(np.mean(ilds[name])),
                "coverage100": len(seen[name]) / len(allowed),
            }
            for name, arr in (("V7", a), ("VieMuse 28k", b))
        },
        "paired_new_minus_old": {
            m: paired(b[:, i], a[:, i])
            for i, m in enumerate(("ndcg10", "recall100", "hit10"))
        },
    }


def main():
    t0 = time.perf_counter()
    old = MusicRecommender(legacy=True)
    new = MusicRecommender()
    assert len(new.ids) == 28665
    assert new.multimodal_config is not None
    assert new.multimodal_config["lyrics"] == 0.0 and new.multimodal_config["audio"] == 0.0
    allowed = set(new.ids)
    mmr = new.multimodal.mmr

    all_queries = load_split()[2]
    val_qs = [q for q in all_queries if q["split"] == "val"]
    test_qs = [q for q in all_queries if q["split"] == "test"]

    ja = json.loads((OUT / "jaccard_audit.json").read_text(encoding="utf8"))
    excluded_08 = sorted({r["right"] for r in ja["pairs"]["train_test"]["hits_ge_0_8"]})
    test_no_08 = [q for q in test_qs if q["playlist_id"] not in set(excluded_08)]

    tracks, _, _ = load_catalog()
    lookup = song_index(tracks)
    observations, source_counts = load_fresh_observations()
    prior = []
    for line in Path("data/processed/playlists.jsonl").read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = {tracks[lookup[t]]["track_id"] for t in r["track_ids"] if t in lookup} & allowed
        if s:
            prior.append(s)

    fresh_qs = []
    rejected = {}
    for obs in observations:
        r = obs.get("playlist")
        if not r:
            rejected["not_parsed_or_out_of_scope"] = rejected.get("not_parsed_or_out_of_scope", 0) + 1
            continue
        ids = list(dict.fromkeys(tracks[lookup[t]]["track_id"] for t in r["track_ids"] if t in lookup))
        ids = [t for t in ids if t in allowed]
        if len(ids) < 4:
            rejected["too_few"] = rejected.get("too_few", 0) + 1
            continue
        s_set = set(ids)
        if any(len(s_set & p) / len(s_set | p) >= 0.9 for p in prior):
            rejected["near_duplicate"] = rejected.get("near_duplicate", 0) + 1
            continue
        ordered = sorted(ids, key=lambda t: hashlib.sha256((obs["requested_id"] + ":" + t).encode()).digest())
        fresh_qs.append({"playlist_id": obs["requested_id"], "seed_ids": ordered[:3], "target_ids": ordered[3:]})
        prior.append(s_set)

    print(f"Evaluating val={len(val_qs)}, test={len(test_qs)}, test_no_08={len(test_no_08)}, fresh={len(fresh_qs)}...", flush=True)
    report = {
        "catalog": len(new.ids),
        "version_label": new.version_label,
        "serving": json.loads((OUT / "serving.json").read_text(encoding="utf8")),
        "fresh_sources": source_counts,
        "fresh_rejected": rejected,
        "validation": evaluate_queries(old, new, mmr, val_qs, allowed),
        "test": evaluate_queries(old, new, mmr, test_qs, allowed),
        "excluded_train_test_jaccard_ge_0_8": excluded_08,
        "test_without_jaccard_ge_0_8": evaluate_queries(old, new, mmr, test_no_08, allowed),
        "fresh": evaluate_queries(old, new, mmr, fresh_qs, allowed),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    out_path = OUT / "final_locked_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
