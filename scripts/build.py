"""Rebuild all evaluation splits from the frozen playlist snapshot."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from load_data import load_audio, song_index


def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf8", newline="\n")


def main():
    manifest = DATA / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf8')).get('version') == 7:
        raise RuntimeError('V7 Zing-only is active. The V6 builder would overwrite the active dataset.')
    ids = json.loads((DATA / "processed/track_ids.json").read_text())
    index = {t: i for i, t in enumerate(ids)}
    with (DATA / "processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    assert ids == [r["track_id"] for r in tracks]
    with (DATA / "processed/id_map.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["song_id", "track_id", "zing_song_id", "huan_id", "source"])
        for i, r in enumerate(tracks):
            zing = r["track_id"] if r["source"] == "zing" else ""
            writer.writerow([i, r["track_id"], zing, r["huan_id"], r["source"]])
    plan = json.loads((ROOT / "source/holdout/plan.json").read_text())
    rows = list(map(json.loads, (DATA / "processed/playlists.jsonl").read_text(encoding="utf8").splitlines()))
    matrices, labels, queries = {}, {}, []
    for split in ("train", "val", "test"):
        labels[split] = []
        cols, ptr = [], [0]
        for row in rows:
            if row["split"] != split:
                continue
            pid = row["playlist_id"]
            labels[split].append(pid)
            songs = sorted(row["track_ids"])
            cols.extend(index[t] for t in songs)
            ptr.append(len(cols))
            if split != "train":
                random.Random(plan["query_seed"] + ":" + pid).shuffle(songs)
                n = plan["seeds"]
                queries.append(dict(split=split, task="main", playlist_id=pid, seed_ids=songs[:n],
                                    excluded_ids=songs[:n], target_ids=songs[n:], requested_seeds=n))
        matrices[split] = csr_matrix((np.ones(len(cols), np.float32), cols, ptr),
                                     shape=(len(ptr)-1, len(ids)))
        matrices[split].sort_indices()
    stats = {}
    train = matrices["train"]
    for name, k in [("full", 0), ("warm", 0), ("kcore/k2", 2), ("kcore/k3", 3), ("kcore/k5", 5)]:
        folder = DATA / "splits" / name
        folder.mkdir(parents=True, exist_ok=True)
        keep = np.ones(train.shape[0], bool)
        active = train.getnnz(0) >= (2 if name == "warm" else max(1, k))
        while k:
            new = np.asarray(train @ active.astype(np.float32)).ravel() >= k
            if np.array_equal(new, keep):
                break
            keep = new
            active = train[keep].getnnz(0) >= k
        allowed = {ids[j] for j in np.flatnonzero(active)}
        dump(folder / "train_track_ids.json", sorted(allowed))
        mapping = {}
        for part, mat in matrices.items():
            projected = mat.copy()
            if name != "full":
                projected.data[~active[projected.indices]] = 0
                projected.eliminate_zeros()
            selected = projected.getnnz(1) > 0
            if part == "train":
                selected &= keep
                fitted = projected[selected]
            mapping[part] = [labels[part][j] for j in np.flatnonzero(selected)]
            save_npz(folder / (part + ".npz"), projected[selected])
        dump(folder / "playlist_ids.json", mapping)
        counts = dict(items=len(allowed), pairs=fitted.nnz, train=fitted.shape[0],
                      val=0, test=0, targets=0, cold=0)
        with (folder / "queries.jsonl").open("w", encoding="utf8", newline="\n") as f:
            for q in queries:
                sub = {key: [t for t in q[key] if name == "full" or t in allowed]
                       for key in ("seed_ids", "excluded_ids", "target_ids")}
                if not sub["seed_ids"] or not sub["target_ids"]:
                    continue
                counts[q["split"]] += 1
                if q["split"] == "test":
                    counts["targets"] += len(sub["target_ids"])
                    counts["cold"] += sum(t not in allowed for t in sub["target_ids"])
                print(json.dumps(dict(q, **sub)), file=f)
        counts["singleton"] = int((fitted.getnnz(0) == 1).sum())
        stats[name] = counts
    dump(DATA / "splits/kcore/selected.json", {"k": 2, "criterion": "Preset least restrictive core"})
    dump(ROOT / "reports/stats.json", stats)
    audio, mask = load_audio(ROOT / "source/audio.csv", song_index(tracks), len(ids))
    fit = audio[mask & (train.getnnz(0) > 0)].astype(np.float64)
    if not len(fit):
        raise ValueError("No train audio")
    scale = fit.std(axis=0)
    scale[scale == 0] = 1
    scaled = (audio[mask] - fit.mean(axis=0)) / scale
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("Invalid standardized audio")
    audio[mask] = scaled / norms
    np.save(DATA / "embeddings/audio.npy", audio)
    np.save(DATA / "embeddings/audio_mask.npy", mask)
    hashes = {}
    for p in sorted(DATA.rglob("*")):
        if p.is_file() and p != DATA / "manifest.json":
            with p.open("rb") as f:
                hashes[p.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    dump(DATA / "manifest.json", dict(version=6, catalog=len(ids), sha256=hashes))
    print(stats)


if __name__ == "__main__":
    main()
