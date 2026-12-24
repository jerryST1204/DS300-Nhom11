"""Validation ablation, rrf_k sweep, and frozen Fresh ZingMP3 benchmark on 28,665 tracks."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from assistant.score_relevance import paired
from load_data import load_catalog, load_split, song_index
from recommendation.evaluator import hit_rate_at_k, ndcg_at_k, recall_at_k, top_100
from recommendation.models.two_tower import TwoTower
from recommendation.multimodal import Multimodal
from recommendation.recommender import MusicRecommender
from scripts.train_and_eval_28k import build_missing_modality_matrix


OUT = Path("reports/full_28k")


def train_tower(ids, x, train, dims=64, batch_size=256, lr=0.001, temp=0.1, epochs=5, seed=42):
    tower = TwoTower(ids, x, np.ones(len(ids), bool), dimensions=dims, seed=seed)
    losses = []
    for ep in range(1, epochs + 1):
        loss, _ = tower.fit_epoch(train, batch_size, lr, temp)
        losses.append(float(loss))
    return tower, losses


def eval_tower_and_pipeline(mm, tower, queries, allowed, cfg):
    mm.local[2] = tower.recommend
    mm.full[2] = tower.recommend
    t_scores = []
    p_scores = []
    for q in queries:
        s = q["seed_ids"]
        y = set(q["target_ids"])
        t_rows = top_100(tower.recommend(s), s, allowed)
        t_rank = [r["track_id"] for r in t_rows]
        t_scores.append([ndcg_at_k(t_rank, y, 10), recall_at_k(t_rank, y, 100), hit_rate_at_k(t_rank, y, 10)])
        p_rows = mm.rank(s, cfg)
        p_rank = [t for t, _ in p_rows]
        p_scores.append([ndcg_at_k(p_rank, y, 10), recall_at_k(p_rank, y, 100), hit_rate_at_k(p_rank, y, 10)])
    t_m = np.mean(t_scores, axis=0).tolist()
    p_m = np.mean(p_scores, axis=0).tolist()
    return (
        dict(zip(("ndcg10", "recall100", "hit10"), t_m)),
        dict(zip(("ndcg10", "recall100", "hit10"), p_m)),
    )


def eval_pipeline(mm, queries, cfg):
    scores = []
    for q in queries:
        s = q["seed_ids"]
        y = set(q["target_ids"])
        ranked = [t for t, _ in mm.rank(s, cfg)]
        scores.append([ndcg_at_k(ranked, y, 10), recall_at_k(ranked, y, 100), hit_rate_at_k(ranked, y, 10)])
    return dict(zip(("ndcg10", "recall100", "hit10"), np.mean(scores, axis=0).tolist()))


def load_fresh_observations():
    sources = [
        Path("reports/final_12k/fresh/observations.jsonl"),
        Path("reports/final_12k/fresh/extension_observations.jsonl"),
        Path("reports/expanded_12k/observations.jsonl"),
    ]
    seen = set()
    observations = []
    source_counts = {}
    for path in sources:
        count = 0
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            obs = json.loads(line)
            rid = obs["requested_id"]
            if rid in seen:
                continue
            seen.add(rid)
            observations.append(obs)
            count += 1
        source_counts[path.as_posix()] = count
    return observations, source_counts


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    zing_cfg = json.loads(Path("reports/zing_only/config.json").read_text(encoding="utf8"))
    m4 = zing_cfg["settings"]["m4"]
    m4_s = m4["settings"]
    dims = int(m4_s.get("dimensions", 64))
    batch_size = int(m4_s.get("batch_size", 256))
    lr = float(m4_s.get("learning_rate", 0.001))
    temp = float(m4_s.get("temperature", 0.1))
    epochs = int(m4.get("best_epoch", 5))
    seed = int(m4_s.get("seed", 42))

    old = MusicRecommender(legacy=True)
    mm = Multimodal(old, subset=False)
    allowed = set(old.ids)
    ix = np.arange(len(old.ids), dtype=int)
    train = load_split()[0]["train"]
    val_qs = [q for q in load_split()[2] if q["split"] == "val"]
    print(f"Loaded 28k catalog ({len(old.ids)} tracks), val={len(val_qs)} queries", flush=True)

    # Part A: Two-Tower 28k ablation on Validation
    ablation_configs = [
        ((1.0, 0.0, 0.0), 0.0),
        ((0.8, 0.1, 0.1), 0.1),
        ((0.6, 0.2, 0.2), 0.1),
    ]
    base_cfg = dict(subset=False, lyrics=0.05, audio=0.05, k=10, **{"lambda": 0.9})
    ckpt_801010 = OUT / "tower_28k_missing_modality.npz"

    ablation_results = []
    towers = {}
    for fw, flag_scale in ablation_configs:
        t_ep = time.perf_counter()
        if fw == (0.8, 0.1, 0.1) and ckpt_801010.exists():
            with np.load(ckpt_801010, allow_pickle=False) as saved:
                assert saved["track_ids"].tolist() == old.ids
                weights = saved["weights"]
            x = build_missing_modality_matrix(mm.features, ix, fw, flag_scale)
            tower = TwoTower(old.ids, x, np.ones(len(old.ids), bool), dimensions=weights.shape[-1])
            tower.weights = weights
            tower.prepare_items()
            losses = None
            print(f"[Part A] Reused checkpoint for {fw} (flag_scale={flag_scale})", flush=True)
        else:
            x = build_missing_modality_matrix(mm.features, ix, fw, flag_scale)
            tower, losses = train_tower(old.ids, x, train, dims, batch_size, lr, temp, epochs, seed)
            print(f"[Part A] Trained {fw} (flag_scale={flag_scale}) in {time.perf_counter() - t_ep:.1f}s, last_loss={losses[-1]:.4f}", flush=True)

        t_metrics, p_metrics = eval_tower_and_pipeline(mm, tower, val_qs, allowed, base_cfg)
        print(f"  -> Tower NDCG@10={t_metrics['ndcg10']:.4f} R@100={t_metrics['recall100']:.4f} | Pipeline NDCG@10={p_metrics['ndcg10']:.4f} R@100={p_metrics['recall100']:.4f}", flush=True)
        ablation_results.append({
            "feature_weights": list(fw),
            "flag_scale": flag_scale,
            "losses": losses,
            "tower_val": t_metrics,
            "pipeline_val": p_metrics,
        })
        towers[fw] = (tower, flag_scale)

    best_ablation = max(ablation_results, key=lambda r: r["pipeline_val"]["ndcg10"])
    win_fw = tuple(best_ablation["feature_weights"])
    win_tower, win_flag = towers[win_fw]
    if win_fw == (0.8, 0.1, 0.1) and ckpt_801010.exists():
        win_ckpt_name = ckpt_801010.name
    else:
        win_ckpt_path = OUT / "tower_28k_selected.npz"
        np.savez(
            win_ckpt_path,
            track_ids=np.array(old.ids),
            weights=win_tower.weights,
            feature_weights=np.array(win_fw, dtype=np.float32),
            flag_scale=np.float32(win_flag),
        )
        win_ckpt_name = win_ckpt_path.name
    print(f"[Part A winner] feature_weights={list(win_fw)} flag_scale={win_flag} ckpt={win_ckpt_name}", flush=True)

    # Part B: rrf_k sweep on Validation (341 queries)
    mm.local[2] = win_tower.recommend
    mm.full[2] = win_tower.recommend
    rrf_results = []
    for k in (10, 20, 40, 60):
        cfg = dict(subset=False, lyrics=0.05, audio=0.05, k=k, **{"lambda": 0.9})
        m = eval_pipeline(mm, val_qs, cfg)
        rrf_results.append({"rrf_k": k, "val": m})
        print(f"[Part B] rrf_k={k}: NDCG@10={m['ndcg10']:.4f} R@100={m['recall100']:.4f} Hit@10={m['hit10']:.4f}", flush=True)

    best_rrf = max(rrf_results, key=lambda r: r["val"]["ndcg10"])
    win_k = int(best_rrf["rrf_k"])
    locked_cfg = dict(subset=False, lyrics=0.05, audio=0.05, k=win_k, **{"lambda": 0.9})
    print(f"[Part B winner] rrf_k={win_k}", flush=True)

    selection_report = {
        "catalog": len(old.ids),
        "validation_queries": len(val_qs),
        "selection_criterion": "Highest full-pipeline Validation NDCG@10 (locked before Fresh scoring)",
        "two_tower_ablation": ablation_results,
        "selected_tower": {
            "feature_weights": list(win_fw),
            "flag_scale": win_flag,
            "checkpoint": win_ckpt_name,
        },
        "rrf_k_sweep": rrf_results,
        "selected_rrf_k": win_k,
        "locked_config": locked_cfg,
    }
    (OUT / "selection_val.json").write_text(json.dumps(selection_report, indent=2), encoding="utf8")

    # Part C: Frozen Fresh ZingMP3 evaluation on 28,665 tracks
    tracks, _, _ = load_catalog()
    lookup = song_index(tracks)
    observations, source_counts = load_fresh_observations()
    prior = []
    for line in Path("data/processed/playlists.jsonl").read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = {tracks[lookup[t]]["track_id"] for t in r["track_ids"] if t in lookup} & allowed
        if s:
            prior.append(s)

    rejected = {}
    rows = []
    v7_scores = []
    vm_scores = []
    for obs in observations:
        r = obs.get("playlist")
        if not r:
            rejected["not_parsed_or_out_of_scope"] = rejected.get("not_parsed_or_out_of_scope", 0) + 1
            continue
        ids = list(dict.fromkeys(tracks[lookup[t]]["track_id"] for t in r["track_ids"] if t in lookup))
        ids = [t for t in ids if t in allowed]
        if len(ids) < 4:
            rejected["too_few"] = rejected.get("too_few", 0) + 1
            continue
        s_set = set(ids)
        if any(len(s_set & p) / len(s_set | p) >= 0.9 for p in prior):
            rejected["near_duplicate"] = rejected.get("near_duplicate", 0) + 1
            continue
        ordered = sorted(ids, key=lambda t: hashlib.sha256((obs["requested_id"] + ":" + t).encode()).digest())
        seeds, targets = ordered[:3], ordered[3:]
        y = set(targets)
        v7_rank = [t for t, _ in old.rank(seeds)]
        vm_rank = [t for t, _ in mm.rank(seeds, locked_cfg)]
        assert len(set(v7_rank)) == 100 and len(set(vm_rank)) == 100
        s_v7 = [ndcg_at_k(v7_rank, y, 10), recall_at_k(v7_rank, y, 100), hit_rate_at_k(v7_rank, y, 10)]
        s_vm = [ndcg_at_k(vm_rank, y, 10), recall_at_k(vm_rank, y, 100), hit_rate_at_k(vm_rank, y, 10)]
        v7_scores.append(s_v7)
        vm_scores.append(s_vm)
        rows.append({
            "id": obs["requested_id"],
            "seeds": seeds,
            "target_count": len(targets),
            "v7": dict(zip(("ndcg10", "recall100", "hit10"), s_v7)),
            "viemuse_28k": dict(zip(("ndcg10", "recall100", "hit10"), s_vm)),
        })
        prior.append(s_set)

    a = np.array(v7_scores)
    b = np.array(vm_scores)
    fresh_report = {
        "catalog": len(old.ids),
        "sources": source_counts,
        "checked": len(observations),
        "accepted": len(rows),
        "rejected": rejected,
        "locked_config": {
            "tower_weights": list(win_fw),
            "flag_scale": win_flag,
            "tower_checkpoint": win_ckpt_name,
            **locked_cfg,
        },
        "scope": "Fresh public ZingMP3 playlists evaluated on full 28,665 catalog with Jaccard < 0.9 deduplication.",
        "metrics": {
            "V7": dict(zip(("ndcg10", "recall100", "hit10"), a.mean(0).tolist())) if len(a) else {},
            "VieMuse 28k": dict(zip(("ndcg10", "recall100", "hit10"), b.mean(0).tolist())) if len(b) else {},
        },
        "paired_new_minus_old": {
            m: paired(b[:, i], a[:, i])
            for i, m in enumerate(("ndcg10", "recall100", "hit10"))
        } if len(a) else {},
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }
    (OUT / "fresh_evaluation.json").write_text(json.dumps(fresh_report, indent=2), encoding="utf8")

    # Update serving.json if winner differs
    serving_path = OUT / "serving.json"
    new_serving = {
        "catalog": "full_28665_missing_modality",
        "tower_weights": list(win_fw),
        "flag_scale": win_flag,
        "tower_checkpoint": win_ckpt_name,
        "rrf_k": win_k,
        "mmr_lambda": locked_cfg["lambda"],
        "content_lyrics": locked_cfg["lyrics"],
        "content_audio": locked_cfg["audio"],
    }
    serving_path.write_text(json.dumps(new_serving, indent=2), encoding="utf8")

    print(json.dumps({k: v for k, v in fresh_report.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
