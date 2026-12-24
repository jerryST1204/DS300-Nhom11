"""Train and evaluate full 28,665-track missing-modality VieMuse vs V7."""
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from assistant.score_relevance import paired
from load_data import load_split
from recommendation.evaluator import hit_rate_at_k, ndcg_at_k, recall_at_k
from recommendation.models.two_tower import TwoTower
from recommendation.multimodal import Multimodal
from recommendation.recommender import MusicRecommender


OUT = Path("reports/full_28k")


def build_missing_modality_matrix(features, ix, weights=(0.8, 0.1, 0.1), flag_scale=0.1):
    w_e, w_a, w_l = weights
    e = np.asarray(features["emotion"][0][ix], dtype=np.float32) * np.sqrt(np.float32(w_e))
    a_vec, a_mask = features["audio"]
    a_m = np.asarray(a_mask[ix], dtype=bool)
    a = np.where(a_m[:, None], np.asarray(a_vec[ix], dtype=np.float32), np.float32(0.0)) * np.sqrt(np.float32(w_a))
    l_vec, l_mask = features["lyrics"]
    l_m = np.asarray(l_mask[ix], dtype=bool)
    l = np.where(l_m[:, None], np.asarray(l_vec[ix], dtype=np.float32), np.float32(0.0)) * np.sqrt(np.float32(w_l))
    flags = np.stack([a_m.astype(np.float32), l_m.astype(np.float32)], axis=1) * np.float32(flag_scale)
    return np.concatenate([e, a, l, flags], axis=1).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    zing_cfg = json.loads(Path("reports/zing_only/config.json").read_text(encoding="utf8"))
    m4 = zing_cfg["settings"]["m4"]
    m4_s = m4["settings"]
    dims = int(m4_s.get("dimensions", 64))
    batch_size = int(m4_s.get("batch_size", 256))
    lr = float(m4_s.get("learning_rate", 0.001))
    temperature = float(m4_s.get("temperature", 0.1))
    epochs = int(m4.get("best_epoch", 5))
    seed = int(m4_s.get("seed", 42))
    feature_weights = (0.8, 0.1, 0.1)
    flag_scale = 0.1

    print(f"Hyperparams: dims={dims} batch={batch_size} lr={lr} temp={temperature} epochs={epochs} seed={seed}", flush=True)
    old = MusicRecommender(legacy=True)
    mm = Multimodal(old, subset=False)
    assert len(old.ids) == 28665 and len(mm.ids) == 28665

    ix = np.arange(len(old.ids), dtype=int)
    x = build_missing_modality_matrix(mm.features, ix, feature_weights, flag_scale)
    print(f"Feature matrix X shape: {x.shape}, dtype: {x.dtype}", flush=True)

    train = load_split()[0]["train"]
    tower = TwoTower(old.ids, x, np.ones(len(old.ids), bool), dimensions=dims, seed=seed)
    losses = []
    for ep in range(1, epochs + 1):
        ep_t = time.perf_counter()
        loss, n_pairs = tower.fit_epoch(train, batch_size, lr, temperature)
        losses.append(float(loss))
        print(f"Epoch {ep}/{epochs}: loss={loss:.4f} pairs={n_pairs} ({time.perf_counter() - ep_t:.1f}s)", flush=True)

    ckpt_path = OUT / "tower_28k_missing_modality.npz"
    np.savez(
        ckpt_path,
        track_ids=np.array(old.ids),
        weights=tower.weights,
        feature_weights=np.array(feature_weights, dtype=np.float32),
        flag_scale=np.float32(flag_scale),
    )
    print(f"Saved checkpoint: {ckpt_path}", flush=True)

    mm.local[2] = tower.recommend
    mm.full[2] = tower.recommend
    cfg = dict(subset=False, lyrics=0.05, audio=0.05, k=10, **{"lambda": 0.9})

    all_queries = load_split()[2]
    allowed = set(old.ids)

    def eval_split(qs):
        scores = {"V7": [], "VieMuse 28k": []}
        for q in qs:
            s = q["seed_ids"]
            y = set(q["target_ids"])
            v7 = old.rank(s)
            vm = mm.rank(s, cfg)
            for name, rows in (("V7", v7), ("VieMuse 28k", vm)):
                ranked = [t for t, _ in rows]
                assert len(set(ranked)) == 100 and set(ranked) <= allowed and not (set(ranked) & set(s))
                scores[name].append([
                    ndcg_at_k(ranked, y, 10),
                    recall_at_k(ranked, y, 100),
                    hit_rate_at_k(ranked, y, 10),
                ])
        a = np.array(scores["V7"])
        b = np.array(scores["VieMuse 28k"])
        return {
            "queries": len(qs),
            "metrics": {
                k: dict(zip(("ndcg10", "recall100", "hit10"), np.mean(v, axis=0).tolist()))
                for k, v in (("V7", a), ("VieMuse 28k", b))
            },
            "paired_new_minus_old": {
                m: paired(b[:, i], a[:, i])
                for i, m in enumerate(("ndcg10", "recall100", "hit10"))
            },
        }

    val_qs = [q for q in all_queries if q["split"] == "val"]
    test_qs = [q for q in all_queries if q["split"] == "test"]
    print(f"Evaluating val ({len(val_qs)}) and test ({len(test_qs)})...", flush=True)
    val_res = eval_split(val_qs)
    test_res = eval_split(test_qs)

    j_path = OUT / "jaccard_audit.json"
    excluded_08 = []
    test_no_dup_08 = None
    if j_path.exists():
        ja = json.loads(j_path.read_text(encoding="utf8"))
        excluded_08 = sorted({r["right"] for r in ja["pairs"]["train_test"]["hits_ge_0_8"]})
        if excluded_08:
            test_no_dup_08 = eval_split([q for q in test_qs if q["playlist_id"] not in set(excluded_08)])
        else:
            test_no_dup_08 = test_res

    report = {
        "catalog": len(old.ids),
        "hyperparams": {
            "dimensions": dims,
            "batch_size": batch_size,
            "learning_rate": lr,
            "temperature": temperature,
            "epochs": epochs,
            "seed": seed,
            "feature_weights": list(feature_weights),
            "flag_scale": flag_scale,
            "content_lyrics": cfg["lyrics"],
            "content_audio": cfg["audio"],
            "rrf_k": cfg["k"],
            "mmr_lambda": cfg["lambda"],
        },
        "losses": losses,
        "validation": val_res,
        "test": test_res,
        "excluded_train_test_jaccard_ge_0_8": excluded_08,
        "test_without_jaccard_ge_0_8": test_no_dup_08,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    serving = {
        "catalog": "full_28665_missing_modality",
        "tower_weights": list(feature_weights),
        "flag_scale": flag_scale,
        "tower_checkpoint": "tower_28k_missing_modality.npz",
        "rrf_k": cfg["k"],
        "mmr_lambda": cfg["lambda"],
        "content_lyrics": cfg["lyrics"],
        "content_audio": cfg["audio"],
    }
    (OUT / "serving.json").write_text(json.dumps(serving, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
