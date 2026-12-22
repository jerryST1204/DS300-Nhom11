"""M1: tìm các bài có cột tương tác tương tự nhau trên train Warm."""

from collections import defaultdict

import numpy as np
from sklearn.preprocessing import normalize


class ItemKNN:
    def __init__(self, train, track_ids):
        self.track_ids = track_ids
        self.index = {t: i for i, t in enumerate(track_ids)}
        if train.shape[1] != len(track_ids) or len(self.index) != len(track_ids):
            raise ValueError("Expected one unique track_id per train column")

        # Mỗi hàng sau khi chuyển vị là một bài. Tích vô hướng sau
        # chuẩn hóa L2 chính là cosine. Cột trống không tạo láng giềng.
        songs = normalize(train.T.tocsr().astype(float))
        similarity = (songs @ songs.T).tocsr()
        similarity.setdiag(0)
        similarity.eliminate_zeros()
        self.neighbors = []
        for i in range(len(track_ids)):
            start, end = similarity.indptr[i:i + 2]
            ids = similarity.indices[start:end]
            scores = similarity.data[start:end]
            order = np.lexsort((ids, -scores))
            self.neighbors.append((ids[order], scores[order]))

    def recommend(self, seed_ids, k):
        if k < 1:
            raise ValueError("k must be positive")
        totals = defaultdict(float)
        # Cố định thứ tự cộng để các điểm gần bằng nhau không đổi theo thứ tự nhập.
        for seed in sorted(seed_ids, key=self.index.__getitem__):
            ids, scores = self.neighbors[self.index[seed]]
            for i, score in zip(ids[:k], scores[:k]):
                totals[int(i)] += float(score)

        order = sorted(totals, key=lambda i: (-totals[i], i))
        return [(self.track_ids[i], totals[i]) for i in order]
