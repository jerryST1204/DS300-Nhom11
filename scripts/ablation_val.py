"""Phase 2. Interleaved, uncached validation with fixed RRF + MMR."""
import json,random,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split,load_catalog
from recommendation.final_eval import build_models,MMR
from recommendation.models.item_knn import ItemKNN
from recommendation.models.als import ImplicitALS
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.evaluator import top_100,ndcg_at_k,recall_at_k

OUT=Path(__file__).resolve().parents[1]/'reports/zing_only'
variants={'Full Hybrid':'1234','Without Item-KNN':'234','Without ALS':'134',
          'Without Content':'124','Without Two-Tower':'123','Collaborative Only':'12','Content Only':'34'}

def validation_inputs():
    cfg=json.loads((OUT/'config.json').read_text())
    s=cfg['settings']
    tracks,v,m=load_catalog()
    ids=[t['track_id'] for t in tracks]
    catalog=set(ids)
    full,mapping,queries=load_split()
    val=[q for q in queries if q['split']=='val']
    assert len(val)==341 and [q['playlist_id'] for q in val]==mapping['val']
    with np.load(OUT/'als.npz') as a:
        assert np.array_equal(a['ids'],ids)
        als=ImplicitALS.__new__(ImplicitALS)
        als.track_ids=ids
        als.index={t:i for i,t in enumerate(ids)}
        als.songs,als.base,als.active=a['songs'],a['base'],a['active']
        als.alpha=s['m2']['settings']['alpha']
    pair=ItemKNN(load_split('warm')[0]['train'],ids),als
    models,_=build_models(s,full['train'],ids,v,m,collaborative=pair,lyrics_weight=s['m3']['lyrics_weight'])
    mmr=MMR(ids,v['emotion'],m['emotion'])
    return cfg,ids,mapping,val,models,mmr

def main():
    cfg,ids,mapping,val,models,mmr=validation_inputs()
    catalog=set(ids)
    s=cfg["settings"]
    systems={name:HybridRRF(ids,[models['m'+i] for i in sources]) for name,sources in variants.items()}
    def rank(system,q):
        initial=system.recommend(q['seed_ids'],s['m5']['best_k'])
        ranked=mmr.rerank(initial,s['m6']['lambda'])
        return top_100(ranked,q['excluded_ids'],catalog)
    rows={k:[] for k in variants}
    covered={k:set() for k in variants}
    rng=random.Random(42)
    for system in systems.values():
        rank(system,val[0])
    for i,q in enumerate(val):
        order=list(variants)
        rng.shuffle(order)
        for k in order:
            start=time.perf_counter()
            result=rank(systems[k],q)
            ms=(time.perf_counter()-start)*1000
            rec=[r['track_id'] for r in result]
            assert len(set(rec))==len(rec) and not set(rec).intersection(q['excluded_ids'])
            covered[k].update(rec)
            t=q['target_ids']
            rows[k].append([ndcg_at_k(rec,t,10),recall_at_k(rec,t,10),recall_at_k(rec,t,100),ms])
        if i%100==0: print(i,flush=True)
    metrics={}
    for k,r in rows.items():
        a=np.array(r)
        metrics[k]=dict(zip(['ndcg@10','recall@10','recall@100'],a[:,:3].mean(0)))
        metrics[k]['catalog_coverage@100']=len(covered[k])/len(ids)
        metrics[k]['p95_ms']=np.percentile(a[:,3],95)
    ref=json.loads((OUT/'val.json').read_text())['metrics']['m6']
    for key,value in metrics['Full Hybrid'].items():
        if key!='p95_ms': assert abs(value-ref[key])<1e-10,(key,value,ref[key])
    report=dict(split='val',manifest=cfg['manifest_sha256'],queries=len(val),rrf_k=s['m5']['best_k'],
                mmr_lambda=s['m6']['lambda'],lyrics_weight=s['m3']['lyrics_weight'],metrics=metrics,
                playlist_ids=mapping['val'],columns=['ndcg@10','recall@10','recall@100','ms'],rows=rows)
    (OUT/'ablation_val.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    for k,d in metrics.items():print(k,*[round(x,6) for x in d.values()])
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()

