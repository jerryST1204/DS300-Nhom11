"""Read-only V6 audit. Run from repository root."""
import io
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_data import BASE, load_catalog, load_split

tracks, vectors, masks = load_catalog()
index = {r["track_id"]: i for i, r in enumerate(tracks)}
emotion = np.asarray(vectors["emotion"])
assert np.isfinite(emotion).all() and len(index) == len(emotion)
print("unique vectors", len(set(map(bytes, emotion))))
for src in ("zing", "huan"):
    rows = [r for r in tracks if r["source"] == src]
    print(src, len(rows), {k: sum(not r[k].strip() for r in rows)
                           for k in ("title", "artist", "page_url", "duration", "huan_id")})
    print("bad durations", sum(bool(r["duration"]) and not float(r["duration"]) > 0 for r in rows))
    print("encoding warnings", sum(any(c in r["title"] + r["artist"] for c in ["�", "Ã¡", "á»", "áº"]) for r in rows))
pairs = Counter((r["title"].strip().casefold(), r["artist"].strip().casefold())
                for r in tracks if r["artist"].strip())
print("same title and artist groups / tracks", sum(n > 1 for n in pairs.values()),
      sum(n for n in pairs.values() if n > 1))
artists = [set(a.strip().casefold() for a in r["artist"].split(",") if a.strip())
           - {"nhiều nghệ sĩ", "various artists"} for r in tracks]
_, _, queries = load_split()
test = [q for q in queries if q["split"] == "test"]
hits = 0
targets = []
for q in test:
    known = set().union(*(artists[index[t]] for t in q["seed_ids"]))
    for t in q["target_ids"]:
        targets.append(index[t])
        hits += bool(known & artists[index[t]])
print("test shared artists, distinct targets, distinct artist names", hits, len(set(targets)),
      len(set().union(*(artists[i] for i in targets))))
print("no lyric seeds", sum(not any(masks["lyrics"][index[i]] for i in q["seed_ids"]) for q in test))
print("artist playlists", sum(r["split"] == "test" and r["title"].casefold().startswith("những bài hát hay nhất của")
      for r in map(json.loads, (BASE / "processed/playlists.jsonl").read_text(encoding="utf8").splitlines())))
rng = random.Random(42)
pool = [i for i, r in enumerate(tracks) if r["source"] == "zing" and artists[i]]
scores = []
for q in queries:
    if q["split"] != "val":
        continue
    members = {index[t] for t in q["seed_ids"] + q["target_ids"]}
    choices = [(i, j) for i in sorted(members) for j in sorted(members)
               if i != j and artists[i] and artists[j] and not artists[i] & artists[j]]
    if choices:
        i, j = rng.choice(choices)
        other = rng.choice(pool)
        while other in members or artists[i] & artists[other]:
            other = rng.choice(pool)
        scores.append((emotion[i] @ emotion[j], emotion[i] @ emotion[other]))
print("validation playlists, same vs random cosine", len(scores), np.mean(scores, axis=0))
delta = np.asarray(scores)[:, 0] - np.asarray(scores)[:, 1]
samples = np.random.default_rng(42).choice(delta, size=(10000, len(delta)))
print("paired cosine difference, playlist bootstrap 95% interval",
      delta.mean(), np.quantile(samples.mean(axis=1), [.025, .975]))
if "--huan" in sys.argv:
    def original(file):
        return subprocess.check_output(["git", "show", "6ec3503734571e8af169a678f40f827f33bdab8f:emotion_artifacts/" + file])
    lookup = {t: j for j, t in enumerate(json.loads(original("song_ids.json")))}
    matched = [(i, lookup[r["huan_id"]]) for i, r in enumerate(tracks) if r["huan_id"] in lookup]
    print("matched IDs", len(matched))
    for key in ("emotion", "summary"):
        raw = np.load(io.BytesIO(original("vietnam_song_" + key + "_embeddings.npy")))
        print(key, "nonzero matches", sum(np.linalg.norm(raw[j]) > 0 and np.allclose(vectors[key][i], raw[j], atol=1e-6) for i, j in matched))
        if key == "emotion":
            cos = [float(vectors[key][i] @ raw[j]) for i, j in matched]
            print("original cosine percentiles", np.percentile(cos, [0, 50, 100]))
