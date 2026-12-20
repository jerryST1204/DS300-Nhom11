"""Giao diện TV3. Khởi tạo một lần và tái sử dụng cho nhiều truy vấn."""
import json

from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split, song_index
from tv2.evaluator import top_100
from tv2.final_eval import ROOT, build_models
from tv2.verify import frozen_settings


class MusicRecommender:
    def __init__(self):
        settings = frozen_settings()
        self.tracks, vectors, masks = load_catalog()
        self.lookup = song_index(self.tracks)
        self.ids = [t["track_id"] for t in self.tracks]
        self.catalog = set(self.ids)
        train = load_split()[0]["train"]
        with threadpool_limits(limits=1, user_api="blas"):
            models, _ = build_models(settings, train, self.ids, vectors, masks)
        self.rank = models["m6"]

    def recommend(self, seed_ids, top_k=100):
        """Nhận danh sách mã bài, trả tối đa 100 kết quả theo thứ tự M6."""
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer from 1 to 100")
        if not isinstance(seed_ids, (list, tuple)):
            raise TypeError("Expected a list of track IDs")
        seeds = {}
        for code in seed_ids:
            if not isinstance(code, str) or code not in self.lookup:
                raise ValueError(f"Unknown track ID: {code!r}")
            seeds[self.ids[self.lookup[code]]] = None
        if not seeds:
            return []
        rows = top_100(self.rank(list(seeds)), seeds, self.catalog)
        return rows[:top_k]


if __name__ == "__main__":
    demo = ROOT / "data/processed/demo_90_10.json"
    seed_ids = json.loads(demo.read_text(encoding="utf8"))[:3]
    model = MusicRecommender()
    print(json.dumps({"seed_ids": seed_ids, "results": model.recommend(seed_ids, 5)}, indent=2))
