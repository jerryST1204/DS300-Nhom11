"""Compare original and 80/10/10 towers with fixed subset ranking."""
import json
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.models.two_tower import TwoTower
from recommendation.recommender import MusicRecommender
from recommendation.multimodal import Multimodal
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.score_relevance import paired
from scripts.evaluate_multimodal_tower import unit, SOURCE
from scripts.tune_multimodal_tower import OUT, SEEDS

def main():
    tracks,v,m=load_catalog()
    ids=json.loads((SOURCE/'subset_ids.json').read_text())
    idx={t['track_id']:i for i,t in enumerate(tracks)}
    ix=[idx[t] for t in ids]
    with np.load(SOURCE/'audio.npz') as f:
        assert f['ids'].tolist()==[t['track_id'] for t in tracks]
        assert f['mask'][ix].all()
        audio=unit(f['audio'][ix].astype(np.float32))
    text=unit(v['emotion'][ix].astype(np.float32))
    lyrics=unit(v['lyrics'][ix].astype(np.float32))
    inputs={'old':text,'weighted':np.concatenate([text*np.sqrt(.8),audio*np.sqrt(.1),lyrics*np.sqrt(.1)],axis=1).astype(np.float32)}
    train=load_npz(SOURCE/'train.npz')
    allowed=set(ids)
    lookup={t:i for i,t in enumerate(ids)}
    queries=[q for q in load_split()[2] if q['split']=='test' and set(q['seed_ids'])<=allowed and set(q['target_ids'])&allowed]
    cfg=json.loads((SOURCE/'locked.json').read_text())['plans']['subset']
    system=Multimodal(MusicRecommender(legacy=True),True)
    scores={}
    results={}
    for name,x in inputs.items():
        for seed in SEEDS:
            model=TwoTower(ids,x,np.ones(len(ids),bool),seed=seed)
            for _ in range(5): model.fit_epoch(train,256,.001,.1)
            if name=='weighted' and seed==42:
                np.savez(OUT/'tower_80_10_10.npz',track_ids=ids,weights=model.weights,epoch=5,
                         feature_weights=[.8,.1,.1],seed=seed)
            system.local[2]=model.recommend
            for mode in ('tower','hybrid'):
                rows=[]
                for q in queries:
                    s=q['seed_ids']
                    ranked=([r['track_id'] for r in top_100(model.recommend(s),s,lookup)]
                            if mode=='tower' else [t for t,_ in system.rank(s,cfg)])
                    y=set(q['target_ids'])&allowed
                    rows.append([ndcg_at_k(ranked,y,10),recall_at_k(ranked,y,100),hit_rate_at_k(ranked,y,10)])
                scores[name,seed,mode]=np.array(rows)
            print(name,seed,flush=True)
    for mode in ('tower','hybrid'):
        a=np.stack([scores['old',s,mode] for s in SEEDS])
        b=np.stack([scores['weighted',s,mode] for s in SEEDS])
        summary=lambda x:dict(zip(('ndcg10','recall100','hit10'),x.mean(axis=(0,1)).tolist()))
        results[mode]=dict(old=summary(a),weighted=summary(b),
                           paired_ndcg=paired(b[:,:,0].mean(0),a[:,:,0].mean(0)),
                           by_seed=[dict(seed=s,old=summary(a[i:i+1]),weighted=summary(b[i:i+1])) for i,s in enumerate(SEEDS)])
    report=dict(queries=len(queries),seeds=SEEDS,hybrid_config={k:cfg[k] for k in ('lyrics','audio','k','lambda')},
                protocol='Same 12728 candidates, seeds and intersected targets. Fixed hybrid parameters and five epochs. Test previously inspected. Checkpoint uses seed 42.',results=results)
    (OUT/'legacy_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
