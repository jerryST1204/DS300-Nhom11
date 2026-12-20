"""M6: xếp lại chính các ứng viên của M5 bằng Maximal Marginal Relevance."""

import numpy as np


class MMR:
    def __init__(self, track_ids, emotion, mask):
        self.index = {t: i for i, t in enumerate(track_ids)}
        self.x = np.array(emotion, dtype=np.float32, copy=True)
        norms = np.linalg.norm(self.x, axis=1)
        if (len(self.index) != len(track_ids) or len(self.x) != len(track_ids)
                or np.shape(mask) != norms.shape or not np.all(mask)
                or not np.all(np.isfinite(norms) & (norms > 0))):
            raise ValueError("Expected a valid Emotion vector for every track")
        self.x /= norms[:, None]

    def diversity_at_10(self, track_ids):
        """Trung bình 1 - cosine trên từng cặp khác nhau trong Top 10."""
        ids = [self.index[t] for t in track_ids[:10]]
        if len(ids) < 2:
            return 0.0
        x = self.x[ids]
        pairs = (x @ x.T)[np.triu_indices(len(ids), k=1)]
        return float(np.mean(1 - np.clip(pairs, -1, 1)))

    def rerank(self, candidates, relevance_weight):
        if not 0 <= relevance_weight <= 1:
            raise ValueError("Expected lambda in [0, 1]")
        if not candidates or relevance_weight == 1:
            return list(candidates)
        ids, scores = zip(*candidates)
        x = self.x[[self.index[t] for t in ids]]
        similarity = np.clip(x @ x.T, -1, 1)
        # Chuẩn hóa điểm RRF trong từng danh sách. Khi hòa, giữ thứ tự M5.
        relevance = np.asarray(scores, dtype=float)
        span = np.ptp(relevance)
        if span > 0:
            relevance = (relevance - relevance.min()) / span
        else:
            relevance = np.ones_like(relevance)
        selected = np.zeros(len(ids), dtype=bool)
        result = []
        values = relevance
        for step in range(len(ids)):
            best = int(np.argmax(values))
            result.append((ids[best], float(values[best])))
            selected[best] = True
            if step == 0:
                redundancy = similarity[best].astype(float)
            else:
                np.maximum(redundancy, similarity[best], out=redundancy)
            values = relevance_weight * relevance - (1 - relevance_weight) * redundancy
            values[selected] = -np.inf
        return result
