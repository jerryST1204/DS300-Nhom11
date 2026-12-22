"""Giao diện TV3. Khởi tạo một lần và tái sử dụng cho nhiều truy vấn."""
import json

from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split, song_index
from music_recommendation.evaluator import top_100
from music_recommendation.final_eval import ROOT, build_models
from music_recommendation.verify import frozen_settings
from music_recommendation.precompute import load_collaborative


def explain_rank(evidence, final_rank, shared_genres):
    """Chỉ mô tả thứ hạng quan sát được, không suy đoán sở thích."""
    names = {"m1": "các bài hay xuất hiện cùng nhau trong playlist",
             "m2": "mẫu kết hợp bài hát học được từ các playlist",
             "m3": "độ giống nhau về nội dung", "m4": "độ phù hợp do mô hình nội dung học được"}
    ranks = evidence["source_ranks"]
    best = min(ranks.values())
    sources = " và ".join(names[n] for n, rank in ranks.items() if rank == best)
    parts = [f"Từ những bài bạn chọn, bài này xếp thứ {best} khi xét {sources}."]
    if len(ranks) > 1:
        parts.append(f"Có {len(ranks)} mô hình đưa bài này vào Top 100.")
    if shared_genres:
        parts.append("Bài này có chung nhãn " + ", ".join(shared_genres) + " với lựa chọn của bạn.")
    if final_rank != evidence["rrf_rank"]:
        parts.append(f"Bước cân bằng độ đa dạng đổi vị trí từ {evidence['rrf_rank']} sang {final_rank}.")
    return " ".join(parts)


class MusicRecommender:
    def __init__(self, *, metadata_variant=None):
        if metadata_variant not in (None, "m3", "m4", "both"):
            raise ValueError("Expected metadata_variant=None, 'm3', 'm4' or 'both'")
        self.metadata_variant = metadata_variant
        self.version_label = ("V6 · M6 · cấu hình Test đã khóa" if metadata_variant is None
                              else "V6 · M6 · thử nghiệm Validation · metadata ở "
                              + {"m3": "M3", "m4": "M4", "both": "M3 và M4"}[metadata_variant])
        settings = frozen_settings()
        self.tracks, vectors, masks = load_catalog()
        self.lookup = song_index(self.tracks)
        self.ids = [t["track_id"] for t in self.tracks]
        self.catalog = set(self.ids)
        train = load_split()[0]["train"]
        with threadpool_limits(limits=1, user_api="blas"):
            pair = load_collaborative(self.ids, settings)
            self.precomputed = pair is not None
            models, _ = build_models(settings, train, self.ids, vectors, masks, collaborative=pair)
            if metadata_variant is None:
                self.rank = models["m6"]
            else:
                from music_recommendation.metadata_validation import metadata_ranker
                self.rank = metadata_ranker(metadata_variant, models, self.tracks, vectors, masks)

    def metadata(self, track_id):
        """Thông tin hiển thị của một bài. Không dùng để thay đổi xếp hạng."""
        if not isinstance(track_id, str) or track_id not in self.lookup:
            raise ValueError(f"Unknown track ID: {track_id!r}")
        track = self.tracks[self.lookup[track_id]]
        year = track["release_year"].strip()
        return {
            "track_id": track["track_id"],
            "title": track["title"],
            "artist": track["artist_normalized"] or track["artist"] or "Chưa rõ nghệ sĩ",
            "zing_url": (track["page_url"] or None) if track["url_basis"] == "zing" else None,
            "genre": [g.strip() for g in track["genre"].split("|") if g.strip()],
            "release_year": int(year) if year else None,
        }

    def recommend(self, seed_ids, top_k=100):
        """Nhận danh sách mã bài, trả tối đa 100 kết quả theo thứ tự M6."""
        return self._rank(self._seeds(seed_ids, top_k), top_k)

    def _seeds(self, seed_ids, top_k):
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer from 1 to 100")
        if not isinstance(seed_ids, (list, tuple)):
            raise TypeError("Expected a list of track IDs")
        seeds = {}
        for code in seed_ids:
            if not isinstance(code, str) or code not in self.lookup:
                raise ValueError(f"Unknown track ID: {code!r}")
            seeds[self.ids[self.lookup[code]]] = None
        return list(seeds)

    def _rank(self, seeds, top_k, evidence=None):
        if not seeds:
            return []
        candidates = self.rank(seeds) if evidence is None else self.rank(seeds, evidence=evidence)
        rows = top_100(candidates, seeds, self.catalog)
        return rows[:top_k]

    def suggest(self, seed_ids, top_k=10, *, explain=False):
        """Khi explain=True, thu bằng chứng ngay trong lượt xếp hạng này."""
        seeds = self._seeds(seed_ids, top_k)
        evidence = {} if explain else None
        rows = self._rank(seeds, top_k, evidence)
        seed_genres = {g for t in seeds for g in self.metadata(t)["genre"]} if explain else set()
        for row in rows:
            row.update(self.metadata(row["track_id"]))
            if explain:
                info = evidence[row["track_id"]]
                shared = sorted(seed_genres.intersection(row["genre"]))
                row["evidence"] = {**info, "matched_genres": shared}
                row["reason"] = explain_rank(info, row["rank"], shared)
        return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-variant", choices=("m3", "m4", "both"))
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    demo = ROOT / "data/processed/demo_90_10.json"
    seed_ids = json.loads(demo.read_text(encoding="utf8"))[:3]
    model = MusicRecommender(metadata_variant=args.metadata_variant)
    print(json.dumps({"version": model.version_label, "metadata_variant": model.metadata_variant,
                      "seed_ids": seed_ids, "results": model.suggest(seed_ids, 5, explain=args.explain)},
                     ensure_ascii=False, indent=2))
