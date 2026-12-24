"""Compare fixed feature similarities on the same intersection catalog and playlist queries."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.score_relevance import paired


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", type=Path, default=Path(".work/audio_lyrics_subset"))
    p.add_argument("--mood", type=Path, default=Path(".work/mood_zero_shot"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    ids = json.loads((args.subset/"track_ids.json").read_text(encoding="utf8"))
    if ids != json.loads((args.mood/"track_ids.json").read_text(encoding="utf8")):
        raise ValueError("Mood ID alignment mismatch")
    tracks, vectors, _ = load_catalog()
    catalog = {t["track_id"]: i for i,t in enumerate(tracks)}
    original = np.array([catalog[t] for t in ids])
    index = {t:i for i,t in enumerate(ids)}
    a = np.load(args.subset/"audio.npy")
    l = np.load(args.subset/"lyrics.npy")
    m = np.load(args.mood/"scores.npy")
    if m.shape != (len(ids),8) or not np.isfinite(m).all():
        raise ValueError("Invalid mood scores")
    # Center each row to compare the relative mood profile.
    m = m - m.mean(axis=1,keepdims=True)
    m /= np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12)
    features = dict(song=np.asarray(vectors["emotion"])[original],
                    summary=np.asarray(vectors["summary"])[original], lyrics=l, audio=a, mood=m)
    weights = {
        "text": dict(song=.5,summary=.5),
        "text_lyrics": dict(song=.45,summary=.45,lyrics=.1),
        "audio_lyrics": dict(song=.405,summary=.405,lyrics=.09,audio=.1),
        "audio_lyrics_mood": dict(song=.3645,summary=.3645,lyrics=.081,audio=.09,mood=.1),
    }
    queries = load_split()[2]
    output = {}
    for split in ("val","test"):
        values = {name:[] for name in weights}
        skipped = 0
        for q in (q for q in queries if q["split"] == split):
            seeds = [index[t] for t in q["seed_ids"] if t in index]
            targets = set(q["target_ids"]) & index.keys()
            if not seeds or not targets:
                skipped += 1
                continue
            excluded = set(q["excluded_ids"])
            scores = {k: x @ x[seeds].mean(axis=0) for k,x in features.items()}
            for name, ws in weights.items():
                s = sum(w*scores[k] for k,w in ws.items())
                order = np.argsort(-s,kind="stable")
                ranked = [ids[i] for i in order if ids[i] not in excluded][:100]
                values[name].append([ndcg_at_k(ranked,targets,10),recall_at_k(ranked,targets,100),ranked])
        n = len(values["text"])
        if not n:
            raise ValueError("No eligible queries")
        summary = {}
        for name, rows in values.items():
            summary[name] = dict(ndcg10=float(np.mean([r[0] for r in rows])),
                                 recall100=float(np.mean([r[1] for r in rows])),
                                 coverage100=len({t for r in rows for t in r[2]})/len(ids))
        diff = {}
        for name, base in [("text_lyrics","text"),("audio_lyrics","text_lyrics"),
                           ("audio_lyrics_mood","audio_lyrics")]:
            diff[name+"_minus_"+base] = {
                metric:paired([r[i] for r in values[name]],[r[i] for r in values[base]])
                for i,metric in enumerate(("ndcg10","recall100"))}
        output[split] = dict(queries=n,skipped=skipped,metrics=summary,paired=diff)
        print(split,n,summary,flush=True)
    report = dict(protocol="Exploratory content cosine on intersection only; same filtered seeds, targets and candidates for each variant. Mood is zero-shot from Lyrics, not independent audio mood. Test previously inspected. Fixed weights, no test tuning.",
                  catalog=len(ids),weights=weights,results=output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
