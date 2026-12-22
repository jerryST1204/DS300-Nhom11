"""Score saved orders, without a second inference run."""
import json
import sys
from collections import Counter

import numpy as np

from music_recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from music_conversation.relevance import ROOT, sample


def paired(a, b, seed=3008):
    delta = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    return dict(mean=float(delta.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()))


def score(rows, queries):
    metrics = {"ndcg10": ndcg_at_k, "recall10": recall_at_k, "hit10": hit_rate_at_k}
    results = []
    for r, q in zip(rows, queries, strict=True):
        assert r["playlist_id"] == q["playlist_id"] and r["seeds"] == q["seed_ids"]
        m7, m8, same = r["m7"], r["m8"], set(r["same_artist"])
        assert len(m7) == len(m8) == len(set(m7)) == 20 and set(m7) == set(m8)
        assert same <= set(m7) and not set(m7).intersection(q["excluded_ids"])
        assert not r["fallback"] or m7 == m8
        targets = q["target_ids"]
        assert targets and not set(q["seed_ids"]).intersection(targets)
        row = dict(playlist_id=r["playlist_id"], target_count=len(targets),
                   target_in_pool=len(set(m7).intersection(targets)))
        for name, ids in [("m7", m7), ("artist_first", sorted(m7, key=lambda x: x not in same)), ("m8", m8)]:
            row[name] = {metric: fn(ids, targets, 10) for metric, fn in metrics.items()}
            row[name]["artist_hits"] = len(set(ids[:10]) & same)
        results.append(row)
    def values(key, method, indices):
        return [results[i][method][key] for i in indices]
    all_ids = list(range(len(results)))
    def summary(indices):
        if not indices:
            return None
        out = {"n": len(indices)}
        for key in [*metrics, "artist_hits"]:
            m7, m8, rule = [values(key, method, indices) for method in ("m7", "m8", "artist_first")]
            out[key] = dict(m7=float(np.mean(m7)), m8=float(np.mean(m8)), artist_first=float(np.mean(rule)),
                            m8_minus_m7=paired(m8, m7), m8_minus_rule=paired(m8, rule))
        return out
    return dict(overall=summary(all_ids),
                no_generic_artist=summary([i for i in all_ids if rows[i]["artist"].casefold() != "nhiều nghệ sĩ"]),
                accepted_only=summary([i for i in all_ids if not rows[i]["fallback"]]),
                fallbacks=dict(Counter(r["fallback"] for r in rows if r["fallback"])),
                ms_p50_p95=np.percentile([r["ms"] for r in rows], [50,95]).tolist(),
                no_target_in_pool=sum(r["target_in_pool"] == 0 for r in results),
                same_artist_available=sum(bool(r["same_artist"]) for r in rows), playlists=results)


if __name__ == "__main__":
    name = sys.argv[1]
    if not name.isidentifier() or not __debug__:
        raise ValueError("Use a valid replay name and enable assertions")
    rows = [json.loads(s) for s in (ROOT / (name+".jsonl")).read_text(encoding="utf8").splitlines()]
    report = score(rows, sample())
    (ROOT / (name+"_scores.json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(report["overall"])
