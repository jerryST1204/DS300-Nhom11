"""Freeze on validation before evaluating all original test queries."""
import json
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.multimodal import Multimodal,OUT
from recommendation.evaluator import ndcg_at_k,recall_at_k,hit_rate_at_k
from assistant.score_relevance import paired

GRID=(0,.05,.1,.15,.2,.3)
BASE=(.1,0,60,.9)
def config(key):
    return dict(zip(['lyrics','audio','k','lambda'],key))
def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False))

def measure(m,rows):
    vals=[]
    all_ids=set()
    for q,r in rows:
        y=set(q['target_ids'])
        vals.append([ndcg_at_k(r,y,10),recall_at_k(r,y,100),hit_rate_at_k(r,y,10),m.mmr.diversity_at_10(r)])
        all_ids.update(r)
    result=dict(zip(['ndcg10','recall100','hit10','ild10'],np.mean(vals,0).tolist()))
    result.update(queries=len(rows),unique=len(all_ids),coverage=len(all_ids)/len(m.model.ids))
    result['objective']=.5*result['ndcg10']+.3*result['recall100']+.2*result['coverage']
    return result

def sweep(m,queries,keys):
    runs=defaultdict(list)
    for q in queries:
        seeds=q['seed_ids']
        (kn,al,tw),scores=m.prepare(seeds)
        content={}
        fusion={}
        for key in keys:
            l,a,k,b=key
            if (l,a) not in content:
                content[l,a]=m.content(seeds,scores,l,a)
            if key[:3] not in fusion:
                fusion[key[:3]]=m.fusion.fuse([kn,al,content[l,a],tw],k)
            ranked=[t for t,_ in m.mmr.rerank(fusion[key[:3]],b)]
            runs[key].append((q,ranked))
    return {key:measure(m,r) for key,r in runs.items()}

def main():
    model=MusicRecommender(legacy=True)
    ms=[Multimodal(model,sub) for sub in (False,True)]
    queries=load_split()[2]
    val=[q for q in queries if q['split']=='val']
    plans={}
    for m,name in zip(ms,['full','subset']):
        trials=sweep(m,val,[(l,a,60,.9) for l in GRID for a in GRID])
        best=max((k for k in trials if min(k[:2])>0),key=lambda k:trials[k]['objective'])
        rerank=sweep(m,val,[(*best[:2],k,b) for k in (10,30,60,100) for b in (.8,.9,.95,1.)])
        win=max(rerank,key=lambda k:rerank[k]['objective'])
        plans[name]=dict(subset=m.subset,**config(win),validation=rerank[win])
        plans[name+'_base']=dict(subset=m.subset,**config(BASE),validation=trials[BASE])
        save(name+'_validation.json',[[dict(**config(k),**v) for k,v in run.items()] for run in (trials,rerank)])
        print(name,plans[name],flush=True)
    selected=max(['full','subset'],key=lambda n:plans[n]['validation']['objective'])
    save('locked.json',dict(selected=selected,plans=plans))
    print('Locked',selected,flush=True)
    cfg=plans['full']
    l,a=cfg['lyrics'],cfg['audio']
    keys=[(x,y,cfg['k'],cfg['lambda']) for x,y in [(0,0),(.1,0),(l,0),(0,a),(l,a)]]
    for split in ('val','test'):
        scores=sweep(ms[0],[q for q in queries if q['split']==split],keys)
        save('control_'+split+'.json',[dict(**config(key),**v) for key,v in scores.items()])
    evaluate(model,ms,queries,plans)

def evaluate(model,ms,queries,plans):
    test=[q for q in queries if q['split']=='test']
    common=[q for q in test if set(q['seed_ids'])<=ms[1].allowed and set(q['target_ids'])&ms[1].allowed]
    results={}
    train=load_split()[0]['train']
    cold=set(np.array(model.ids)[train.getnnz(0)==0])
    for name in ['full_base','full','subset_base','subset']:
        cfg=plans[name]
        m=ms[int(cfg['subset'])]
        rows=[]
        for q in test:
            seeds=q['seed_ids']
            candidates=model.rank(seeds) if name=='full_base' else m.rank(seeds,cfg)
            ranked=[t for t,_ in candidates]
            assert len(set(ranked))==100 and not set(seeds)&set(ranked)
            rows.append((q,ranked))
        r=measure(m,rows)
        r['common']=measure(m,[(q,x) for q,x in rows if q in common])
        r['cold_hits']=sum(len(set(q['target_ids'])&cold&set(x)) for q,x in rows)
        r['cold_total']=sum(len(set(q['target_ids'])&cold) for q,x in rows)
        r['outside_seeds']=sum(not set(q['seed_ids'])<=m.allowed for q in test)
        values=[[fn(x,q['target_ids'],k) for q,x in rows] for fn,k in [(ndcg_at_k,10),(recall_at_k,100)]]
        if name=='full_base': baseline=values
        else: r['paired']=[paired(v,b) for v,b in zip(values,baseline)]
        results[name]=r
        save('test.json',results)
        print(name,r['ndcg10'],r['recall100'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
