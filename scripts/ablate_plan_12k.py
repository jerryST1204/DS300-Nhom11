"""Feature and seed ablations for the active catalog on validation only."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from assistant.score_relevance import paired

def main():
    model=MusicRecommender()
    mm=model.multimodal
    cfg=model.multimodal_config
    qs=[q for q in load_split()[2] if q['split']=='val' and set(q['seed_ids'])<=model.catalog
        and set(q['target_ids'])&model.catalog]
    scores={}
    for q in qs:
        seeds=q['seed_ids']
        targets=set(q['target_ids'])&model.catalog
        # Exclude all original seeds even in the single-seed condition.
        for n in (1,3):
            selected=seeds[:n]
            (kn,als,tw),similarities=mm.prepare(selected)
            for l,a in ((0.,0.),(.05,0.),(0.,.05),(.05,.05)):
                co=mm.content(selected,similarities,l,a)
                fused=mm.fusion.fuse([kn,als,co,tw],cfg['k'])
                ranked=mm.mmr.rerank(fused,cfg['lambda'])
                ids=[t for t,_ in ranked if t not in seeds]
                scores.setdefault((n,l,a),[]).append([ndcg_at_k(ids,targets,10),recall_at_k(ids,targets,100)])
    base=np.array(scores[3,0.,0.])
    rows=[]
    for (n,l,a),v in scores.items():
        v=np.array(v)
        rows.append(dict(seeds=n,lyrics=l,audio=a,ndcg10=float(v[:,0].mean()),
                         recall100=float(v[:,1].mean()),ndcg_minus_three_no_features=paired(v[:,0],base[:,0])))
    out=Path('reports/experiment_12k/ablation.json')
    out.write_text(json.dumps(dict(queries=len(qs),split='validation',rows=rows),indent=2),encoding='utf8')
    print('Saved',out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
