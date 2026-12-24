"""Run ranking, cold-start and feature experiments on the active 12k release."""
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.models.popularity import MostPopular
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.score_relevance import paired
from recommendation.multimodal import OUT as SOURCE

OUT=Path('reports/experiment_12k')

def main():
    OUT.mkdir(exist_ok=False)
    model=MusicRecommender()
    mm=model.multimodal
    assert len(model.ids)==12728
    ids=model.ids
    lookup={t:i for i,t in enumerate(ids)}
    train=load_npz(SOURCE/'train.npz')
    support=train.getnnz(axis=0)
    queries=load_split()[2]
    cfg=model.multimodal_config
    pop=MostPopular(train,ids)
    fusion=HybridRRF(ids,[])
    result=dict(catalog=len(ids),train_playlists=train.shape[0],interactions=int(train.nnz),
                protocol='Original playlist split. All seeds in 12k, targets intersected with 12k. Test previously inspected.',splits={})
    for split in ('val','test'):
        queries_split=[q for q in queries if q['split']==split]
        qs=[dict(q,target_ids=sorted(set(q['target_ids']) & model.catalog)) for q in queries_split
            if set(q['seed_ids']) <= model.catalog and set(q['target_ids']) & model.catalog]
        names=['Most Popular','Item-KNN','Implicit ALS','Content Cosine','Two-Tower','RRF','RRF + MMR']
        values={n:[] for n in names}
        seen={n:set() for n in names}
        cold={str(lo):{n:[] for n in names} for lo in (0,1,3,10)}
        for q in qs:
            seeds=q['seed_ids']; targets=q['target_ids']
            sources,scores=mm.prepare(seeds)
            kn,als,tw=sources
            content=mm.content(seeds,scores,cfg['lyrics'],cfg['audio'])
            popular=top_100(pop.recommend(seeds),seeds,model.catalog)
            fused=fusion.fuse([kn,als,content,tw],cfg['k'])
            final=mm.mmr.rerank(fused,cfg['lambda'])
            lists=[[r['track_id'] for r in rows] for rows in (popular,kn,als,content,tw)]
            lists += [[t for t,_ in rows] for rows in (fused,final)]
            for name,rank in zip(names,lists):
                seen[name].update(rank)
                values[name].append([ndcg_at_k(rank,targets,10),recall_at_k(rank,targets,10),
                                     recall_at_k(rank,targets,100),hit_rate_at_k(rank,targets,10),
                                     mm.mmr.diversity_at_10(rank)])
                for lo,hi in ((0,1),(1,3),(3,10),(10,float('inf'))):
                    relevant=[t for t in targets if lo<=support[lookup[t]]<hi]
                    if relevant:
                        cold[str(lo)][name].append(recall_at_k(rank,relevant,100))
        metrics={n:dict(zip(('ndcg10','recall10','recall100','hit10','ild10'),
                            np.mean(values[n],axis=0).tolist()),coverage100=len(seen[n])/len(ids)) for n in names}
        groups={lo:{n:dict(queries=len(v),recall100=float(np.mean(v)) if v else None)
                    for n,v in group.items()} for lo,group in cold.items()}
        result['splits'][split]=dict(original_queries=len(queries_split),queries=len(qs),metrics=metrics,cold=groups)
        print(split,len(qs),metrics['RRF + MMR'],flush=True)
    (OUT/'ranking.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
