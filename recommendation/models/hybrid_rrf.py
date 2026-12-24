"""M5: gộp các bảng xếp hạng bằng Reciprocal Rank Fusion."""

from collections import defaultdict
from functools import partial
import json

import numpy as np

from load_data import load_split
from recommendation.evaluator import top_100


class HybridRRF:
    def __init__(self, track_ids, recommenders):
        self.index = {t: i for i, t in enumerate(track_ids)}
        self.recommenders = recommenders

    def recommend(self, seed_ids, k, *, evidence=None):
        lists = (top_100(fn(seed_ids), seed_ids, self.index) for fn in self.recommenders)
        return self.fuse(lists, k, evidence=evidence)

    def fuse(self, lists, k, *, evidence=None, weights=None):
        """Gộp các Top 100 đã lọc. Chỉ thu bằng chứng khi bên gọi yêu cầu."""
        if k < 0:
            raise ValueError("RRF constant must be nonnegative")
        totals = defaultdict(float)
        ranks = defaultdict(dict) if evidence is not None else None
        if weights is not None:
            lists = list(lists)
            if (len(weights) != len(lists) or not np.isfinite(weights).all()
                    or min(weights, default=0) < 0 or sum(weights) <= 0):
                raise ValueError("Expected one nonnegative weight per source and positive total")
        for source, rows in enumerate(lists, 1):
            weight = 1 if weights is None else weights[source-1]
            if not weight:
                continue
            for row in rows:
                totals[row["track_id"]] += weight / (k + row["rank"])
                if ranks is not None:
                    ranks[row["track_id"]][f"m{source}"] = row["rank"]
        order = sorted(totals, key=lambda t: (-totals[t], self.index[t]))
        if evidence is not None:
            evidence.clear()
            for pos, t in enumerate(order[:100], 1):
                evidence[t] = {"source_ranks": ranks[t], "rrf_rank": pos,
                               "rrf_score": totals[t], "rrf_k": k}
        return [(t, totals[t]) for t in order[:100]]


def build_hybrid(root, track_ids, vectors, masks):
    """Dùng cấu hình M1–M4 đã chọn trên validation cùng phiên bản dữ liệu."""
    reports = []
    for name in ("m1", "m2", "m3", "m4"):
        path = root / "recommendation/results/validation" / f"{name}_validation.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["split"] != "val" or report["dataset"] != "V6 Full":
            raise ValueError(f"Expected Full validation report for {name}")
        reports.append(report)
    if len({r["data_commit"] for r in reports}) != 1:
        raise ValueError("Inconsistent data commits in M1-M4 reports")
    return build_from_settings(root, track_ids, vectors, masks, *reports)


def build_from_settings(root, track_ids, vectors, masks, m1, m2, m3, m4, *, collaborative=None, lyrics_weight=None):
    """Dựng các mô hình từ cấu hình truyền vào, không đọc báo cáo validation."""
    from recommendation.models.als import ImplicitALS
    from recommendation.models.content_cosine import ContentCosine
    from recommendation.models.item_knn import ItemKNN
    from recommendation.models.two_tower import TwoTower

    checkpoint = root / m4["checkpoint"]
    # Cấu hình V6 đã khóa trước khi chuyển hồ sơ Test vào results/test.
    # The immutable experiment lock records the original package path.
    if m4["checkpoint"] in ("tv2/frozen_m4.npz", "recommendation/frozen_m4.npz"):
        checkpoint = root / "recommendation/results/test/frozen_m4.npz"
    if m4["checkpoint"] == "exports/m4_validation.npz":
        # M5/M6 dùng trọng số V6 đã khóa, kể cả khi máy mới chưa có exports.
        from recommendation.verify import frozen_settings
        if frozen_settings()["m4"]["best_epoch"] != m4["best_epoch"]:
            raise ValueError("M4 validation selection differs from frozen model")
        checkpoint = root / "recommendation/results/test/frozen_m4.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Restore the original M4 checkpoint from the RECOMMENDATION package: {checkpoint}")
    with np.load(checkpoint) as saved:
        if int(saved["epoch"]) != m4["best_epoch"]:
            raise ValueError("M4 checkpoint epoch differs from validation report")
    tower = TwoTower.load(checkpoint, track_ids, vectors["emotion"], masks["emotion"])
    if collaborative is None:
        train = load_split("warm")[0]["train"]
        knn = ItemKNN(train, track_ids)
        als = ImplicitALS(train, track_ids, factors=m2["best_factors"], **m2["settings"])
    else:
        knn, als = collaborative
    content = ContentCosine(track_ids, vectors, masks)
    sources = [
        partial(knn.recommend, k=m1["best_k"]),
        als.recommend,
        partial(content.recommend, features=m3["best_features"], lyrics_weight=lyrics_weight),
        tower.recommend,
    ]
    config = {
        "source_commit": m1["data_commit"],
        "m1_k": m1["best_k"],
        "m2": dict(factors=m2["best_factors"], **m2["settings"]),
        "m3_features": m3["best_features"],
        "m4_epoch": m4["best_epoch"],
    }
    return HybridRRF(track_ids, sources), config
