"""Chấm từng truy vấn Full với danh sách đã lọc trùng."""

from math import log2
from statistics import mean
from time import perf_counter


def recall_at_k(recommended, targets, k):
    relevant = set(targets)
    if not relevant:
        return 0.0
    hits = set(recommended[:k]) & relevant
    return len(hits) / len(relevant)


def hit_rate_at_k(recommended, targets, k):
    return float(bool(set(recommended[:k]) & set(targets)))


def ndcg_at_k(recommended, targets, k):
    relevant = set(targets)
    dcg = 0.0
    for rank, track_id in enumerate(recommended[:k], start=1):
        if track_id in relevant:
            dcg += 1 / log2(rank + 1)

    ideal_hits = min(k, len(relevant))
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def top_100(candidates, excluded_ids, catalog):
    """Nhận các cặp (track_id, score) theo thứ tự tốt nhất trước."""
    seen = set(excluded_ids)
    results = []
    for track_id, score in candidates:
        if track_id not in catalog:
            raise ValueError(f"Unknown track_id: {track_id}")
        if track_id in seen:
            continue
        seen.add(track_id)
        results.append({"track_id": track_id, "score": score, "rank": len(results) + 1})
        if len(results) == 100:
            break
    return results


def evaluate_validation(recommend, validation, track_ids, *, diversity=None):
    """Chỉ truyền các mã seed cho hàm xếp hạng."""
    if not validation or any(q["split"] != "val" for q in validation):
        raise ValueError("Expected validation queries only")
    return score_queries(recommend, validation, track_ids, diversity=diversity)


def score_queries(recommend, queries, track_ids, *, diversity=None):
    catalog = set(track_ids)
    covered = set()
    diversities = []
    recalls_100, recalls_10, ndcgs, hits, times = [], [], [], [], []

    for q in queries:
        start = perf_counter()
        candidates = recommend(q["seed_ids"])
        results = top_100(candidates, q["excluded_ids"], catalog)
        times.append((perf_counter() - start) * 1000)

        ids = [row["track_id"] for row in results]
        covered.update(ids)
        if diversity is not None:
            diversities.append(diversity(ids))
        targets = q["target_ids"]
        recalls_100.append(recall_at_k(ids, targets, 100))
        recalls_10.append(recall_at_k(ids, targets, 10))
        ndcgs.append(ndcg_at_k(ids, targets, 10))
        hits.append(hit_rate_at_k(ids, targets, 10))

    metrics = {
        "queries": len(queries),
        "recall@100": mean(recalls_100),
        "recall@10": mean(recalls_10),
        "ndcg@10": mean(ndcgs),
        "hit_rate@10": mean(hits),
        "unique_tracks@100": len(covered),
        "catalog_size": len(catalog),
        "catalog_coverage@100": len(covered) / len(catalog),
        "mean_latency_ms": mean(times),
    }
    if diversities:
        metrics["ild@10"] = mean(diversities)
    return metrics
