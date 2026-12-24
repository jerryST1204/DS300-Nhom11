"""Evaluate the full hybrid ranking on the fixed Audio/Lyrics intersection."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN
from recommendation.models.two_tower import TwoTower
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from assistant.score_relevance import paired


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument('--fusion',action='store_true')
    p.add_argument('--neighbors',action='store_true')
    p.add_argument('--selected-mood',action='store_true')
    args=p.parse_args()
    if args.neighbors and not args.fusion: p.error('use --fusion with --neighbors')
    if args.output.exists(): raise FileExistsError(args.output)
    sub=Path(".work/audio_lyrics_subset")
    ids=json.loads((sub/"track_ids.json").read_text(encoding="utf8"))
    if ids!=json.loads(Path(".work/mood_zero_shot/track_ids.json").read_text(encoding="utf8")):
        raise ValueError("Mood ID alignment mismatch")
    tracks,vectors,masks=load_catalog()
    full_ids=[t["track_id"] for t in tracks]
    full_index={t:i for i,t in enumerate(full_ids)}
    ix=np.array([full_index[t] for t in ids])
    index={t:i for i,t in enumerate(ids)}
    song=np.asarray(vectors["emotion"])[ix]
    summary=np.asarray(vectors["summary"])[ix]
    lyrics=np.load(sub/"lyrics.npy")
    audio=np.load(sub/"audio.npy")
    mood=np.load(".work/mood_zero_shot/scores.npy")
    mood=mood-mood.mean(axis=1,keepdims=True)
    mood/=np.maximum(np.linalg.norm(mood,axis=1,keepdims=True),1e-12)
    features=dict(song=song,summary=summary,lyrics=lyrics,audio=audio,mood=mood)
    cfg=json.loads(Path("reports/zing_only/config.json").read_text(encoding="utf8"))["settings"]
    weights={"text":dict(song=.5,summary=.5),
             "text_lyrics":dict(song=.45,summary=.45,lyrics=.1),
             "audio_lyrics":dict(song=.405,summary=.405,lyrics=.09,audio=.1),
             "audio_lyrics_mood":dict(song=.3645,summary=.3645,lyrics=.081,audio=.09,mood=.1)}
    if args.fusion:
        from scripts.mood_fusion import OUT, RATIOS
        assert ids==json.loads((OUT/'track_ids.json').read_text())
        for ratio in RATIOS:
            key=f'audio_{ratio}'
            x=np.load(OUT/(key+'.npy'))
            x-=x.mean(axis=1,keepdims=True)
            features[key]=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            weights[key]={**{k:v*.9 for k,v in weights['audio_lyrics'].items()},key:.1}
    if args.neighbors:
        x=np.load(OUT/'neighbors.npy')
        features['neighbors']=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        weights['neighbors']={**{k:v*.9 for k,v in weights['audio_lyrics'].items()},'neighbors':.1}
    if args.selected_mood:
        with np.load('.work/mood_calibration/scores.npz') as z:
            assert z['ids'].tolist() == ids
            x = z['descriptions_only']
        features['selected_mood'] = x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        weights['selected_mood'] = {**{k:v*.9 for k,v in weights['audio_lyrics'].items()}, 'selected_mood':.1}
    with np.load("reports/zing_only/als.npz") as f:
        assert np.array_equal(f["ids"],full_ids)
        als=ImplicitALS.__new__(ImplicitALS)
        als.songs,als.base,als.active=f["songs"],f["base"],f["active"]
    als.track_ids,als.index,als.alpha=full_ids,full_index,cfg["m2"]["settings"]["alpha"]
    output={}
    with threadpool_limits(limits=1):
        knn=ItemKNN(load_split("warm")[0]["train"],full_ids)

        tower=TwoTower.load(Path(cfg["m4"]["checkpoint"]),full_ids,vectors["emotion"],masks["emotion"])
        mmr=MMR(ids,song,np.ones(len(ids),bool))
        fusion=HybridRRF(ids,[])
        queries=load_split()[2]
        for split in ("val","test"):
            if args.fusion and split=='test':
                val=output['val']['metrics']
                selected=max(['audio_25','audio_50','audio_75'],key=lambda k:(val[k]['ndcg10'],val[k]['recall100']))
                weights={k:weights[k] for k in ['text','text_lyrics','audio_lyrics','audio_lyrics_mood','audio_0','audio_100',selected]+(['neighbors'] if args.neighbors else [])}
                if args.selected_mood:
                    weights['selected_mood'] = {**{k:v*.9 for k,v in weights['audio_lyrics'].items()}, 'selected_mood':.1}
            results={name:[] for name in weights}
            for q in (q for q in queries if q["split"]==split):
                seeds=[t for t in q["seed_ids"] if t in index]
                targets=set(q["target_ids"]) & index.keys()
                if not seeds or not targets: continue
                excluded=q["excluded_ids"]
                seed_ix=[index[t] for t in seeds]
                def restricted(source):
                    return top_100(((t,s) for t,s in source if t in index),excluded,index)
                kn=restricted(knn.recommend(seeds,cfg["m1"]["best_k"]))
                al=restricted(als.recommend(seeds))
                tw=restricted(tower.recommend(seeds))
                scores={k:x @ x[seed_ix].mean(axis=0) for k,x in features.items()}
                for name,ws in weights.items():
                    score=sum(w*scores[k] for k,w in ws.items())
                    order=np.argsort(-score,kind="stable")
                    co=restricted((ids[i],float(score[i])) for i in order)
                    fused=fusion.fuse(([dict(r) for r in part] for part in (kn,al,co,tw)),cfg["m5"]["best_k"])
                    ranked=[t for t,_ in mmr.rerank(fused,cfg["m6"]["lambda"])]
                    results[name].append((ndcg_at_k(ranked,targets,10),recall_at_k(ranked,targets,100),ranked))
            summary={}
            for name,rows in results.items():
                summary[name]=dict(ndcg10=float(np.mean([r[0] for r in rows])),
                                   recall100=float(np.mean([r[1] for r in rows])),
                                   coverage100=len({t for r in rows for t in r[2]})/len(ids))
            diff={}
            for name,base in [("text_lyrics","text"),("audio_lyrics","text_lyrics"),
                              ("audio_lyrics_mood","audio_lyrics")]+[(k,b) for k in weights if k=="neighbors" or (k.startswith("audio_") and k[6:].isdigit()) for b in ("audio_lyrics","audio_lyrics_mood")]:
                diff[name+"_minus_"+base]={metric:paired([r[i] for r in results[name]],
                    [r[i] for r in results[base]]) for i,metric in enumerate(("ndcg10","recall100"))}
            if args.selected_mood:
                diff['selected_mood_minus_audio_lyrics']={metric:paired([r[i] for r in results['selected_mood']],
                    [r[i] for r in results['audio_lyrics']]) for i,metric in enumerate(("ndcg10","recall100"))}
            output[split]=dict(queries=len(results["text"]),metrics=summary,paired=diff)
            print(split,summary,flush=True)
    report=dict(catalog=len(ids),weights=weights,results=output,
                protocol="Restricted intersection catalog; fixed full-catalog trained KNN/ALS/Two-Tower, RRF+MMR. Seeds and targets restricted to intersection; skip empty. Mood is zero-shot lyric similarity. Previously viewed test, exploratory.")
    if args.fusion:
        report.update(selected=selected,ratios_validation=list(RATIOS),protocol="Fixed hybrid on restricted subset. Mood 10%, select mixed ratio by validation NDCG then recall. audio_lyrics_mood is old lyrics-only Mood. Previously inspected test.")
    if args.neighbors: report['neighbors']='75% centered lyric cosine + 25% mean of 32 train audio neighbors excluding primary artist'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
