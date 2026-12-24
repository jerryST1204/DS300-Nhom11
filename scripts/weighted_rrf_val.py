"""Phase 3. Compare fixed weights on shared validation retrieval lists."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.ablation_val import validation_inputs,OUT
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.evaluator import top_100,ndcg_at_k,recall_at_k

WEIGHTS=dict(Baseline=[25]*4,A=[15,20,30,35],B=[10,20,35,35],
             C=[20,30,20,30],D=[15,15,35,35])

def main():
    cfg,ids,mapping,val,models,mmr=validation_inputs()
    previous=json.loads((OUT/'ablation_val.json').read_text())
    assert previous['playlist_ids']==mapping['val'] and previous['manifest']==cfg['manifest_sha256']
    s=cfg['settings']
    fusion=HybridRRF(ids,[models[f'm{i}'] for i in range(1,5)])
    rows={k:[] for k in WEIGHTS}
    covered={k:set() for k in WEIGHTS}
    for q in val:
        seeds=q['seed_ids']
        lists=[top_100(fn(seeds),seeds,fusion.index) for fn in fusion.recommenders]
        for name,w in WEIGHTS.items():
            assert sum(w)==100
            fused=fusion.fuse(lists,s['m5']['best_k'],weights=[i/100 for i in w])
            ranked=mmr.rerank(fused,s['m6']['lambda'])
            rec=[r['track_id'] for r in top_100(ranked,q['excluded_ids'],fusion.index)]
            assert not set(rec).intersection(q['excluded_ids'])
            covered[name].update(rec)
            t=q['target_ids']
            rows[name].append([ndcg_at_k(rec,t,10),recall_at_k(rec,t,10),recall_at_k(rec,t,100)])
    base=np.array(rows['Baseline'])
    np.testing.assert_allclose(base,np.array(previous['rows']['Full Hybrid'])[:,:3],rtol=0,atol=1e-12)
    ix=np.random.default_rng(42).integers(0,len(val),(10000,len(val)))
    metrics={}
    for name,r in rows.items():
        a=np.array(r)
        d=(a-base)[:,0]
        boot=d[ix].mean(1)
        metrics[name]=dict(ndcg10=a[:,0].mean(),recall10=a[:,1].mean(),recall100=a[:,2].mean(),
                           coverage100=len(covered[name])/len(ids),delta=d.mean(),
                           ci95=np.quantile(boot,[.025,.975]).tolist(),
                           bonferroni=np.quantile(boot,[.00625,.99375]).tolist())
        print(name,metrics[name])
    report=dict(split='val',manifest=previous['manifest'],playlist_ids=mapping['val'],weights_pct=WEIGHTS,
                sources=['Item-KNN','Implicit ALS','Content Cosine','Two-Tower'],rrf_k=s['m5']['best_k'],
                mmr_lambda=s['m6']['lambda'],lyrics_weight=s['m3']['lyrics_weight'],
                bootstrap=dict(seed=42,repeats=10000,paired=True,comparisons=4),
                metrics=metrics,columns=['ndcg10','recall10','recall100'],rows=rows)
    (OUT/'weighted_rrf_val.json').write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
