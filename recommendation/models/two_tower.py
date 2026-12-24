"""M4: hai mạng tanh độc lập học từ các playlist train và đặc trưng nội dung."""

import numpy as np


def training_pairs(train, rng):
    """Mỗi lượt xuất hiện làm đích một lần. Lấy tối đa 3 bài khác cùng hàng."""
    parts = []
    for row, n in enumerate(np.diff(train.indptr)):
        if n < 2:
            continue
        ids = rng.permutation(train.indices[train.indptr[row]:train.indptr[row + 1]])
        block = np.full((n, 5), -1, dtype=np.int32)
        block[:, 0] = row
        block[:, 1] = ids
        for j in range(1, min(4, n)):
            block[:, j + 1] = np.roll(ids, j)
        parts.append(block)
    pairs = np.concatenate(parts)
    rng.shuffle(pairs)
    return pairs


def encode(x, weights):
    hidden = np.tanh(x @ weights)
    norm = np.sqrt((hidden * hidden).sum(axis=1, keepdims=True) + 1e-12)
    return hidden / norm, hidden, norm


def backward(x, state, grad):
    unit, hidden, norm = state
    tangent = grad - unit * (unit * grad).sum(axis=1, keepdims=True)
    return x.T @ (tangent * (1 - hidden**2) / norm)


def batch_loss(query, item, same_playlist, temperature):
    # Không coi bài khác trong cùng playlist hoặc đích trùng là ví dụ âm.
    logits = (query @ item.T) / temperature
    mask = same_playlist.copy()
    np.fill_diagonal(mask, False)
    logits[mask] = -np.inf
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    den = probs.sum(axis=1, keepdims=True)
    loss = (np.log(den[:, 0]) - logits.diagonal()).mean()
    probs /= den
    probs[np.diag_indices(len(query))] -= 1
    probs /= len(query) * temperature
    return float(loss), probs @ item, probs.T @ query


class TwoTower:
    def __init__(self, track_ids, emotion, mask, dimensions=64, seed=42):
        self.ids = track_ids
        self.index = {t: i for i, t in enumerate(track_ids)}
        self.x = np.array(emotion, dtype=np.float32, copy=True)
        if len(self.index) != len(track_ids) or len(self.x) != len(track_ids):
            raise ValueError("Invalid catalog alignment")
        norms = np.linalg.norm(self.x, axis=1)
        if not np.all(mask) or not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("M4 requires valid Emotion vectors for the full catalog")
        self.x /= norms[:, None]
        self.rng = np.random.default_rng(seed)
        initial = self.rng.normal(0, 0.1, (self.x.shape[1], dimensions)).astype(np.float32)
        self.weights = np.stack([initial, initial])
        self.m = np.zeros_like(self.weights)
        self.v = np.zeros_like(self.weights)
        self.step = 0
        self.items = None

    def fit_epoch(self, train, batch_size, learning_rate, temperature):
        pairs = training_pairs(train, self.rng)
        total = 0
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            rows, targets, seeds = batch[:, 0], batch[:, 1], batch[:, 2:]
            valid = seeds >= 0
            qx = (self.x[seeds.clip(min=0)] * valid[:, :, None]).sum(axis=1)
            qx /= valid.sum(axis=1, keepdims=True)
            ix = self.x[targets]
            q = encode(qx, self.weights[0])
            i = encode(ix, self.weights[1])
            known = train[rows][:, targets].toarray().astype(bool)
            loss, dq, di = batch_loss(q[0], i[0], known, temperature)
            total += len(batch) * loss
            grad = np.stack([backward(qx, q, dq), backward(ix, i, di)])
            # Adam cập nhật riêng hai bộ trọng số.
            self.step += 1
            self.m = 0.9 * self.m + 0.1 * grad
            self.v = 0.999 * self.v + 0.001 * grad**2
            m = self.m / (1 - 0.9**self.step)
            v = self.v / (1 - 0.999**self.step)
            self.weights -= learning_rate * m / (np.sqrt(v) + 1e-8)
        self.prepare_items()
        return total / len(pairs), len(pairs)

    def prepare_items(self):
        self.items = encode(self.x, self.weights[1])[0]

    @classmethod
    def load(cls, path, track_ids, emotion, mask):
        """Nạp trọng số để xếp hạng trên đúng danh mục đã dùng khi học."""
        with np.load(path) as saved:
            if not np.array_equal(saved["track_ids"], track_ids):
                raise ValueError("Checkpoint catalog mismatch")
            weights = saved["weights"]
        model = cls(track_ids, emotion, mask, dimensions=weights.shape[-1])
        if weights.shape != model.weights.shape or not np.isfinite(weights).all():
            raise ValueError("Invalid tower weights")
        model.weights = weights
        model.prepare_items()
        return model

    def recommend(self, seed_ids):
        if not seed_ids:
            return []
        if self.items is None:
            raise RuntimeError("Prepare item vectors before ranking")
        seeds = [self.index[t] for t in seed_ids]
        profile = self.x[seeds].mean(axis=0, keepdims=True)
        query = encode(profile, self.weights[0])[0][0]
        scores = self.items @ query
        order = np.argsort(-scores, kind="stable")
        return ((self.ids[i], float(scores[i])) for i in order)
