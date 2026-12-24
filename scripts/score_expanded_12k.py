"""Score fixed evaluation supplements with the frozen VieMuse release."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from scripts.expand_evaluation_12k import OUT, FRESH, read, lines, ordered, write
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from recommendation.models.hybrid_rrf import HybridRRF
from assistant.score_relevance import paired

def main():
    if (OUT/'results.json').exists(): raise FileExistsError('Results already exist')
    model=MusicRecommender(); mm=model.multimodal
    ids=model.ids; ix={t:i for i,t in enumerate(ids)}
    assert ids==read(Path('reports/multimodal/subset_ids.json'))
    support=load_npz('reports/multimodal/train.npz').getnnz(axis=0)
    prior=read(FRESH/'scores_extended.json')['rows']
    sets=[set(r['track_ids']) & ix.keys() for r in lines(Path('data/processed/playlists.jsonl'))]
    sets += [set(r['seeds']+r['targets']) for r in prior]
    observations=lines(OUT/'observations.jsonl'); fresh=[]; rejected=Counter()
    for obs in observations:
        row=obs['playlist']
        if not row: rejected['not_parsed_or_out_of_scope']+=1; continue
        mapped=set()
        for t in row['track_ids']:
            if t in model.lookup:
                canonical=model.tracks[model.lookup[t]]['track_id']
                if canonical in ix: mapped.add(canonical)
        if len(mapped)<4: rejected['too_few']+=1; continue
        if any(s and len(mapped&s)/len(mapped|s)>=.9 for s in sets): rejected['near_duplicate']+=1; continue
        pid=obs['requested_id']; order=ordered(mapped,'fresh:'+pid)
        fresh.append(dict(playlist_id=pid,seed_ids=order[:3],target_ids=order[3:])); sets.append(mapped)
    orig=[q for q in lines(Path('data/splits/full/queries.jsonl')) if set(q['seed_ids'])<=ix.keys() and set(q['target_ids'])&ix.keys()]
    orig={s:[dict(q, target_ids=sorted(set(q['target_ids'])&ix.keys())) for q in orig if q['split']==s] for s in ('val','test')}
    extra=read(OUT/'internal_supplement.json')
    for s in extra:
        for q in extra[s]:
            assert set(q['seed_ids'])<=ix.keys() and set(q['target_ids'])<=ix.keys()
    # Keep original and reconstructed queries separately identifiable.
    batches={'val_original':orig['val'],'val_supplement':extra['val'],
             'test_original':orig['test'],'test_supplement':extra['test'],'fresh_new':fresh}
    results={}
    for name,qs in batches.items():
        rows=[]
        for n,q in enumerate(qs,1):
            seeds=q['seed_ids']; targets=q['target_ids']
            assert not set(seeds)&set(targets)
            ranked=[t for t,_ in model.rank(seeds)]
            cold=[t for t in targets if support[ix[t]]==0]
            rows.append(dict(id=q['playlist_id'],ndcg10=ndcg_at_k(ranked,targets,10),
                recall100=recall_at_k(ranked,targets,100),cold_targets=len(cold),
                cold_recall100=recall_at_k(ranked,cold,100) if cold else None))
            if n%50==0: print(name,n,'/',len(qs),flush=True)
        cold=[r['cold_recall100'] for r in rows if r['cold_targets']]
        results[name]=dict(queries=len(rows),ndcg10=float(np.mean([r['ndcg10'] for r in rows])) if rows else None,
            recall100=float(np.mean([r['recall100'] for r in rows])) if rows else None,
            cold_queries=len(cold),cold_recall100=float(np.mean(cold)) if cold else None,rows=rows)
        print(name,len(rows),'cold',len(cold),flush=True)
    # Paired comparison on only the new public playlists, with identical targets and catalog.
    old=MusicRecommender(legacy=True); fusion=HybridRRF(ids,[]); pair=[]
    for q,r in zip(fresh,results['fresh_new']['rows'],strict=True):
        seeds=q['seed_ids']; targets=q['target_ids']; lists=[]
        for fn in old.lyric_sources:
            lists.append(top_100(((t,v) for t,v in fn(seeds) if t in model.catalog),seeds,model.catalog))
        rank=[t for t,_ in mm.mmr.rerank(fusion.fuse(lists,old.rrf_k),old.mmr_lambda)]
        pair.append([r['ndcg10'],ndcg_at_k(rank,targets,10),r['recall100'],recall_at_k(rank,targets,100)])
    arr=np.array(pair)
    comparison={}
    if len(arr):
        comparison=dict(viemuse_ndcg10=float(arr[:,0].mean()),previous_ndcg10=float(arr[:,1].mean()),
          viemuse_recall100=float(arr[:,2].mean()),previous_recall100=float(arr[:,3].mean()),
          paired_ndcg10=paired(arr[:,0],arr[:,1]),paired_recall100=paired(arr[:,2],arr[:,3]))
    write(OUT/'results.json',dict(checked=len(observations),rejected=dict(rejected),batches=results,
        fresh_comparison=comparison,notes='Internal supplements are exploratory; original test was inspected. '
        'Cold counts are distinct queries with at least one target absent from frozen train. '
        'Fresh queries are from remaining official Zing playlists, filtered for overlap.'))
    print('fresh comparison',comparison,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
