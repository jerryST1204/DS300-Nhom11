"""Run from project root with python -m scripts.paper_preview OUTPUT_DIR."""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split,load_catalog
from recommendation.recommender import MusicRecommender
from recommendation.models.popularity import MostPopular
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.evaluator import top_100,ndcg_at_k,recall_at_k
from assistant.benchmark import run
from assistant.seeds import SeedFinder

def main():
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    finder=SeedFinder()
    save('nlu.json',[run(s,finder) for s in ('dev','validation','holdout')])
    model=MusicRecommender()
    ids=model.ids
    matrices,mapping,queries=load_split()
    train=matrices['train']
    freq=dict(zip(ids,train.getnnz(0)))
    pop=MostPopular(train,ids)
    fusion=HybridRRF(ids,[])
    _,v,m=load_catalog()
    mmr=MMR(ids,v['emotion'],m['emotion'])
    names=['Most Popular','Item-KNN','Implicit ALS','Content Cosine','Two-Tower','RRF','RRF + MMR']
    assert not set(mapping['train']) & (set(mapping['val'])|set(mapping['test']))
    assert not set(mapping['val']) & set(mapping['test'])
    for split in ('test','val'):
        rows=[]
        for q in queries:
            if q['split']!=split: continue
            seeds=q['seed_ids']
            target=set(q['target_ids'])
            assert len(seeds)==3 and set(seeds)==set(q['excluded_ids']) and not target.intersection(seeds)
            lists=[top_100(fn(seeds),seeds,model.catalog) for fn in [pop.recommend,*model.lyric_sources]]
            fused=fusion.fuse(lists[1:],model.rrf_k)
            ranks=[[x['track_id'] for x in a] for a in lists]+[[t for t,_ in a] for a in (fused,mmr.rerank(fused,model.mmr_lambda))]
            if not rows: assert ranks[-1]==[x['track_id'] for x in model.recommend(seeds)]
            group=[{t for t in target if lo<=freq[t]<hi} for lo,hi in [(0,1),(1,3),(3,10),(10,np.inf)]]
            rows.append((ranks,target,group))
        data={'n':len(rows),'group_n':[sum(bool(g[i]) for _,_,g in rows) for i in range(4)],'models':{}}
        for j,name in enumerate(names):
            scores=[[ndcg_at_k(a[j],b,10),recall_at_k(a[j],b,10),recall_at_k(a[j],b,100)] for a,b,_ in rows]
            coverage=len({t for a,_,_ in rows for t in a[j][:10]})/len(ids)
            cold=[float(np.mean([recall_at_k(a[j],g[i],100) for a,_,g in rows if g[i]])) for i in range(4)]
            data['models'][name]=np.mean(scores,axis=0).tolist()+[coverage]+cold
        data['columns']=['ndcg10','recall10','recall100','coverage10','cold','1-2','3-9','10+']
        save(split+'.json',data)
        print(split,len(rows),data['models']['RRF + MMR'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
