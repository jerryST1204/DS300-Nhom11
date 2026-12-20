"""M0 dùng duy nhất số playlist train chứa mỗi bài."""


class MostPopular:
    def __init__(self, train, track_ids):
        if train.shape[1] != len(track_ids):
            raise ValueError("Train columns and catalog size differ")
        counts = train.getnnz(axis=0)
        # Khi bằng điểm, ưu tiên song_id nhỏ hơn. Bài chưa gặp có điểm 0.
        order = sorted(range(len(track_ids)), key=lambda i: (-int(counts[i]), i))
        self.ranking = [(track_ids[i], int(counts[i])) for i in order]

    def recommend(self, seed_ids):
        # M0 dùng cùng bảng xếp hạng cho mọi playlist. Evaluator sẽ loại excluded_ids.
        return self.ranking
