"""M3: so sánh từng loại đặc trưng riêng và lấy trung bình các điểm khả dụng."""

import numpy as np


class ContentCosine:
    def __init__(self, track_ids, vectors, masks):
        self.track_ids = track_ids
        self.index = {t: i for i, t in enumerate(track_ids)}
        self.features = {}
        if len(self.index) != len(track_ids):
            raise ValueError("Duplicate track_id")
        for name, matrix in vectors.items():
            mask = np.asarray(masks[name], dtype=bool)
            if mask.shape != (len(track_ids),) or matrix.shape[0] != len(track_ids):
                raise ValueError(f"Catalog mismatch: {name}")
            # Sao chép trước khi chuẩn hóa để giữ nguyên dữ liệu của the dataset.
            values = np.array(matrix, dtype=np.float32, copy=True)
            values[~mask] = 0
            norms = np.linalg.norm(values, axis=1)
            valid = mask & (norms > 0) & np.isfinite(norms)
            values[~valid] = 0
            norms[~valid] = 1
            values /= norms[:, None]
            self.features[name] = (values, valid)

    def recommend(self, seed_ids, features, lyrics_weight=None):
        if lyrics_weight is not None:
            if not 0 <= lyrics_weight <= 1 or set(features) != {'emotion', 'summary', 'lyrics'}:
                raise ValueError('Weighted mode requires emotion, summary and lyrics')
            weights = {'emotion': (1-lyrics_weight)/2, 'summary': (1-lyrics_weight)/2,
                       'lyrics': lyrics_weight}
        else:
            weights = dict.fromkeys(features, 1.0)
        seeds = np.array([self.index[t] for t in seed_ids], dtype=int)
        totals = np.zeros(len(self.track_ids))
        counts = np.zeros(len(self.track_ids), dtype=float)
        for name in features:
            weight = weights[name]
            if weight == 0:
                continue
            values, valid = self.features[name]
            available = seeds[valid[seeds]]
            if not len(available):
                continue
            # Tích với trung bình các seed đã chuẩn hóa = trung bình cosine.
            scores = values @ values[available].mean(axis=0)
            totals[valid] += weight * scores[valid]
            counts[valid] += weight

        ids = np.flatnonzero(counts)
        totals[ids] /= counts[ids]
        order = ids[np.argsort(-totals[ids], kind="stable")]
        return ((self.track_ids[i], float(totals[i])) for i in order)
