"""Lưu M1 và M2 từ Warm Train để demo dùng lại. Các lần học vẫn dùng dữ liệu gốc."""
import json
import warnings
from zipfile import BadZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.final_eval import ROOT, RECOMMENDATION, LOCK, digest
from recommendation.models.item_knn import ItemKNN
from recommendation.models.als import ImplicitALS
from recommendation.verify import frozen_settings

FOLDER = RECOMMENDATION / "results/precomputed"


def signature(settings):
    return {"manifest": digest(ROOT / "data/manifest.json"), "lock": digest(LOCK),
            "k": settings["m1"]["best_k"], "factors": settings["m2"]["best_factors"],
            "als": settings["m2"]["settings"],
            "code": {name: digest(RECOMMENDATION / name) for name in
                     ("models/item_knn.py", "models/als.py", "precompute.py")}}


def save_collaborative(folder, ids, settings, knn, als):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "warm.npz"
    k = settings["m1"]["best_k"]
    offsets = np.cumsum([0] + [min(k, len(idx)) for idx, _ in knn.neighbors])
    np.savez_compressed(path, ids=ids, offsets=offsets,
                        indices=np.concatenate([i[:k] for i, _ in knn.neighbors]),
                        scores=np.concatenate([s[:k] for _, s in knn.neighbors]),
                        active=als.active, songs=als.songs[als.active], base=als.base)
    info = {"inputs": signature(settings), "sha256": digest(path)}
    (folder / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")


def load_collaborative(ids, settings, folder=FOLDER):
    try:
        return _load(ids, settings, folder)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        warnings.warn(f"Cannot load M1/M2 cache ({exc}). Rebuilding from Warm Train.")
        return None


def _load(ids, settings, folder):
    path = folder / "warm.npz"
    manifest = folder / "manifest.json"
    if not path.is_file() or not manifest.is_file():
        return None
    info = json.loads(manifest.read_text(encoding="utf8"))
    if info["inputs"] != signature(settings) or digest(path) != info["sha256"]:
        warnings.warn("M1/M2 cache mismatch. Rebuilding from Warm Train.")
        return None
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], ids):
            return None
        ptr, idx, scores = data["offsets"], data["indices"], data["scores"]
        knn = ItemKNN.__new__(ItemKNN)
        als = ImplicitALS.__new__(ImplicitALS)
        knn.track_ids = als.track_ids = ids
        knn.index = als.index = {t: i for i, t in enumerate(ids)}
        knn.neighbors = [(idx[a:b], scores[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]
        als.active, als.base = data["active"], data["base"]
        als.alpha = settings["m2"]["settings"]["alpha"]
        als.songs = np.zeros((len(ids), settings["m2"]["best_factors"]))
        als.songs[als.active] = data["songs"]
    return knn, als


if __name__ == "__main__":
    config = frozen_settings()
    track_ids = [t["track_id"] for t in load_catalog()[0]]
    train = load_split("warm")[0]["train"]
    with threadpool_limits(limits=1, user_api="blas"):
        model = ImplicitALS(train, track_ids, factors=config["m2"]["best_factors"],
                            **config["m2"]["settings"])
        save_collaborative(FOLDER, track_ids, config, ItemKNN(train, track_ids), model)
    print(FOLDER)
