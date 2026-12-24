"""Audit splits and select fusion weights on validation for VieMuse 12k."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.score_relevance import paired

OUT=Path('reports/final_12k')
WEIGHTS={'current':[1,1,1,1], 'collaborative':[1.5,1.5,.5,.5],
         'recall':[1.2,1.5,.7,.6], 'tower':[.8,.8,1,1.4], 'content':[.8,.8,1.5,.9]}

def main():
    OUT.mkdir(exist_ok=False)
    model=MusicRecommender()
    mm=model.multimodal
    cfg=model.multimodal_config
    _,mapping,queries=load_split()
    ids={s:json.loads((Path('reports/multimodal')/(s+'_ids.json')).read_text()) for s in ('train','val','test')}
    overlaps={a+'_'+b:len(set(ids[a])&set(ids[b])) for a,b in [('train','val'),('train','test'),('val','test')]}
    assert not any(overlaps.values())
    original={s:set(mapping[s]) for s in mapping}
    assert not any(original[a]&original[b] for a,b in [('train','val'),('train','test'),('val','test')])
    train=load_npz('reports/multimodal/train.npz')
    assert train.shape[1]==len(model.ids)
    # Near-duplicate playlist sets are screened separately from identifier overlap.
    from load_data import BASE
    playlists=[json.loads(x) for x in (BASE/'processed/playlists.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    audit=dict(id_overlap=overlaps, original_id_overlap=0, train_rows=train.shape[0],
               train_interactions=int(train.nnz), feature_masks={k:int(v[1][mm.ix].sum()) for k,v in mm.features.items()})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    def evaluate(split,weights):
        qs=[q for q in queries if q['split']==split and set(q['seed_ids'])<=model.catalog
            and set(q['target_ids'])&model.catalog]
        result={k:[] for k in weights}
        for q in qs:
            seeds=q['seed_ids']; targets=set(q['target_ids'])&model.catalog
            (kn,als,tw),scores=mm.prepare(seeds)
            co=mm.content(seeds,scores,cfg['lyrics'],cfg['audio'])
            for name,w in weights.items():
                fused=mm.fusion.fuse([kn,als,co,tw],cfg['k'],weights=w)
                ranked=[t for t,_ in mm.mmr.rerank(fused,cfg['lambda'])]
                result[name].append([ndcg_at_k(ranked,targets,10),recall_at_k(ranked,targets,100)])
        return {k:np.array(v) for k,v in result.items()}
    def summary(rows):
        return {k:dict(queries=len(v),ndcg10=float(v[:,0].mean()),recall100=float(v[:,1].mean())) for k,v in rows.items()}
    val=evaluate('val',WEIGHTS)
    base=val['current'].mean(0)
    # Require no decrease in validation NDCG; maximize recall among eligible configurations.
    eligible=[k for k,v in val.items() if v[:,0].mean()>=base[0]-1e-12]
    winner=max(eligible,key=lambda k:val[k][:,1].mean())
    locked=dict(winner=winner,weights=WEIGHTS,validation=summary(val),
                selection='Highest validation Recall@100 without reducing validation NDCG@10')
    (OUT/'locked.json').write_text(json.dumps(locked,indent=2))
    test=evaluate('test',{k:WEIGHTS[k] for k in dict.fromkeys(('current',winner))})
    result=dict(**locked,test=summary(test),paired_test={m:paired(test[winner][:,i],test['current'][:,i])
                for i,m in enumerate(('ndcg10','recall100'))},
                caveat='Test previously inspected. No automatic change to serving configuration.')
    (OUT/'fusion.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
