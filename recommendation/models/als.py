"""M2 Implicit ALS trên ma trận tương tác nhị phân."""

import numpy as np


def solve_profile(base, observed, alpha):
    """Cập nhật một vector. Tương tác có độ tin cậy 1 + alpha, ô trống có độ tin cậy 1."""
    left = base + alpha * (observed.T @ observed)
    right = (1 + alpha) * observed.sum(axis=0)
    return np.linalg.solve(left, right)


def update_rows(matrix, fixed, penalty, alpha):
    base = fixed.T @ fixed + penalty
    result = np.zeros((matrix.shape[0], fixed.shape[1]))
    for row in np.flatnonzero(np.diff(matrix.indptr)):
        start, end = matrix.indptr[row:row + 2]
        observed = fixed[matrix.indices[start:end]]
        result[row] = solve_profile(base, observed, alpha)
    return result


class ImplicitALS:
    def __init__(self, train, track_ids, factors, iterations, alpha, regularization, seed):
        self.track_ids = track_ids
        self.index = {t: i for i, t in enumerate(track_ids)}
        if train.shape[1] != len(track_ids) or len(self.index) != len(track_ids):
            raise ValueError("Expected one unique track_id per train column")
        if factors < 1 or iterations < 1 or alpha < 0 or regularization <= 0:
            raise ValueError("Invalid ALS parameters")
        train = train.tocsr()
        if not np.all(train.data == 1) or not train.has_canonical_format:
            raise ValueError("Expected binary CSR without duplicates and with sorted indices")
        by_song = train.T.tocsr()
        self.active = np.diff(by_song.indptr) > 0
        self.alpha = alpha
        penalty = regularization * np.eye(factors)
        rng = np.random.default_rng(seed)
        songs = rng.normal(0, 0.01, (len(track_ids), factors))
        songs[~self.active] = 0
        for _ in range(iterations):
            playlists = update_rows(train, songs, penalty, alpha)
            songs = update_rows(by_song, playlists, penalty, alpha)
        self.songs = songs
        self.base = songs.T @ songs + penalty

    def recommend(self, seed_ids):
        # Playlist mới chỉ dùng seed có tương tác train, không tra hàng validation.
        indices = sorted({self.index[t] for t in seed_ids})
        known = [i for i in indices if self.active[i]]
        if not known:
            return []
        profile = solve_profile(self.base, self.songs[known], self.alpha)
        scores = self.songs @ profile
        # Giữ thứ tự song_id khi bằng điểm. Evaluator sẽ loại excluded_ids.
        ids = np.flatnonzero(self.active)
        order = ids[np.argsort(-scores[ids], kind="stable")]
        return ((self.track_ids[i], float(scores[i])) for i in order)
