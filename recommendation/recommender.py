"""Giao diện the dialogue layer. Khởi tạo một lần và tái sử dụng cho nhiều truy vấn."""
import json
import hashlib

from threadpoolctl import threadpool_limits
import numpy as np

from load_data import load_catalog, load_split, song_index
from recommendation.evaluator import top_100
from recommendation.final_eval import ROOT, build_models
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN


def zing_settings():
    """Chỉ dùng cấu hình được huấn luyện lại trên danh mục Zing-only."""
    config = json.loads((ROOT / 'reports/zing_only/config.json').read_text(encoding='utf8'))
    digest = hashlib.sha256((ROOT / 'data/manifest.json').read_bytes()).hexdigest()
    if config['manifest_sha256'] != digest or config['dataset'] != 'Zing-only v7':
        raise ValueError('Zing-only configuration does not match the dataset')
    return config['settings']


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
    def __init__(self, *, metadata_variant=None, legacy=False):
        if metadata_variant not in (None, "m3", "m4", "both"):
            raise ValueError("Expected metadata_variant=None, 'm3', 'm4' or 'both'")
        self.metadata_variant = metadata_variant
        self.version_label = ("Zing-only v7 · RRF + MMR" if metadata_variant is None
                              else "V6 · M6 · thử nghiệm Validation · metadata ở "
                              + {"m3": "M3", "m4": "M4", "both": "M3 và M4"}[metadata_variant])
        settings = zing_settings()
        self.tracks, vectors, masks = load_catalog()
        selection = json.loads((ROOT / 'reports/lyrics_comparison/serving.json').read_text(encoding='utf8'))
        lyrics_weight = selection['lyrics_weight']
        if selection['lyrics_catalog'] != 'expanded':
            raise ValueError('Unknown Lyrics catalog')
        self.lookup = song_index(self.tracks)
        self.ids = [t["track_id"] for t in self.tracks]
        self.catalog = set(self.ids)
        train = load_split()[0]["train"]
        with threadpool_limits(limits=1, user_api="blas"):
            with np.load(ROOT / 'reports/zing_only/als.npz', allow_pickle=False) as saved:
                if not np.array_equal(saved['ids'], self.ids):
                    raise ValueError('Zing-only ALS catalog mismatch')
                als = ImplicitALS.__new__(ImplicitALS)
                als.track_ids = self.ids
                als.index = {t: i for i, t in enumerate(self.ids)}
                als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
                als.alpha = settings['m2']['settings']['alpha']
            pair = (ItemKNN(load_split('warm')[0]['train'], self.ids), als)
            self.precomputed = pair is not None
            models, _ = build_models(settings, train, self.ids, vectors, masks, collaborative=pair,
                                     lyrics_weight=lyrics_weight)
            self.lyric_sources = [models[f"m{i}"] for i in range(1,5)]
            self.rrf_k = settings["m5"]["best_k"]
            self.mmr_lambda = settings["m6"]["lambda"]
            if metadata_variant is None:
                self.rank = models["m6"]
            else:
                from recommendation.metadata_validation import metadata_ranker
                self.rank = metadata_ranker(metadata_variant, models, self.tracks, vectors, masks)
        full_release = ROOT / "reports/full_28k/serving.json"
        release = ROOT / "reports/tower_weight_search/serving.json"
        self.multimodal_config = None
        if not legacy and metadata_variant is None and full_release.exists():
            from recommendation.multimodal import Multimodal
            from functools import partial
            serving = json.loads(full_release.read_text(encoding="utf8"))
            if serving["catalog"] != "full_28665_missing_modality":
                raise ValueError("Unknown full 28k VieMuse release")
            full_ckpt = full_release.parent / serving["tower_checkpoint"]
            cfg = dict(subset=False, lyrics=serving["content_lyrics"], audio=serving["content_audio"],
                       k=serving["rrf_k"], **{"lambda": serving["mmr_lambda"]})
            self.multimodal_config = cfg
            self.multimodal = Multimodal(self, False)
            self.multimodal.set_full_missing_modality_tower(full_ckpt)
            self.lyric_sources[2] = partial(self.multimodal.recommend_content, config=cfg)
            self.rank = partial(self.multimodal.rank, config=cfg)
            self.rrf_k, self.mmr_lambda = cfg["k"], cfg["lambda"]
            self.version_label = "VieMuse · 28.665 bài · Missing-Modality 80/10/10 → RRF → MMR"
        elif not legacy and metadata_variant is None and release.exists():
            from recommendation.multimodal import Multimodal
            from functools import partial
            serving = json.loads(release.read_text(encoding="utf8"))
            if serving["catalog"] != "audio_lyrics_12728" or serving["tower_weights"] != [.8,.1,.1]:
                raise ValueError("Unknown VieMuse release")
            subset_release = release.parent / serving["tower_checkpoint"]
            cfg = dict(subset=True, lyrics=serving["content_lyrics"], audio=serving["content_audio"],
                       k=serving["rrf_k"], **{"lambda": serving["mmr_lambda"]})
            self.multimodal_config = cfg
            self.multimodal = Multimodal(self, True)
            self.multimodal.set_weighted_tower(subset_release)
            self.ids = self.multimodal.ids
            self.catalog = set(self.ids)
            self.lookup = {alias: i for alias,i in self.lookup.items()
                           if self.tracks[i]['track_id'] in self.catalog}
            self.lyric_sources[2] = partial(self.multimodal.recommend_content, config=cfg)
            self.rank = partial(self.multimodal.rank, config=cfg)
            self.rrf_k, self.mmr_lambda = cfg["k"], cfg["lambda"]
            self.version_label = "VieMuse · 12.728 bài · Two-Tower 80/10/10 → RRF → MMR"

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
            seeds[self.tracks[self.lookup[code]]["track_id"]] = None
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
