"""Evaluate zero-training-support targets on frozen query batches."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from scripts.expand_evaluation_12k import OUT,FRESH,read,lines,ordered,write
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import recall_at_k,ndcg_at_k

def main():
    if (OUT/'cold_results.json').exists(): raise FileExistsError('Cold results already exist')
    model=MusicRecommender(); ix={t:i for i,t in enumerate(model.ids)}
    support=load_npz('reports/multimodal/train.npz').getnnz(axis=0)
    old=read(FRESH/'scores_extended.json')['rows']
    fresh=[dict(playlist_id=r['id'],seed_ids=r['seeds'],target_ids=r['targets']) for r in old]
    prior=lines(OUT/'observations.jsonl'); sets=[set(r['seeds']+r['targets']) for r in old]
    sets += [set(r['track_ids'])&ix.keys() for r in lines(Path('data/processed/playlists.jsonl'))]
    for obs in prior:
        r=obs['playlist']
        if not r: continue
        mapped={model.tracks[model.lookup[t]]['track_id'] for t in r['track_ids'] if t in model.lookup} & ix.keys()
        if len(mapped)<4 or any(s and len(mapped&s)/len(mapped|s)>=.9 for s in sets): continue
        order=ordered(mapped,'fresh:'+obs['requested_id'])
        fresh.append(dict(playlist_id=obs['requested_id'],seed_ids=order[:3],target_ids=order[3:])); sets.append(mapped)
    original=[dict(q,target_ids=sorted(set(q['target_ids'])&ix.keys())) for q in lines(Path('data/splits/full/queries.jsonl'))
        if set(q['seed_ids'])<=ix.keys() and set(q['target_ids'])&ix.keys()]
    extra=read(OUT/'internal_supplement.json')
    batches={'internal_test': [q for q in original if q['split']=='test']+extra['test'],
             'fresh_previously_scored':fresh[:len(old)],'fresh_extension':fresh[len(old):]}
    output={}
    for name,qs in batches.items():
        rows=[]
        for q in qs:
            targets=[t for t in q['target_ids'] if support[ix[t]]==0]
            if not targets: continue
            ranked=[t for t,_ in model.rank(q['seed_ids'])]
            rows.append(dict(id=q['playlist_id'],cold_targets=len(targets),recall100=recall_at_k(ranked,targets,100),
                             ndcg10=ndcg_at_k(ranked,targets,10)))
        output[name]=dict(queries=len(rows),cold_targets=sum(r['cold_targets'] for r in rows),
            recall100=float(np.mean([r['recall100'] for r in rows])) if rows else None,
            ndcg10=float(np.mean([r['ndcg10'] for r in rows])) if rows else None,rows=rows)
    write(OUT/'cold_results.json',dict(definition='Targets with zero occurrences in frozen train matrix; metrics averaged by query, cold targets only. Fresh original was previously inspected.',batches=output))
    print({k:{a:b for a,b in v.items() if a!='rows'} for k,v in output.items()},flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
