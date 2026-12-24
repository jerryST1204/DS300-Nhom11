"""Score unused archived playlists as a separate retrospective supplement."""
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from scripts.expand_evaluation_12k import OUT,FRESH,read,lines,ordered,write
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import ndcg_at_k,recall_at_k,top_100
from recommendation.models.hybrid_rrf import HybridRRF
from assistant.score_relevance import paired

def main():
    plan=OUT/'retrospective_plan.json'; result=OUT/'retrospective_results.json'
    if result.exists(): raise FileExistsError('Retrospective result already exists')
    model=MusicRecommender(); ix={t:i for i,t in enumerate(model.ids)}
    support=load_npz('reports/multimodal/train.npz').getnnz(axis=0)
    base=lines(Path('data/processed/playlists.jsonl'))
    sets=[set(r['track_ids'])&ix.keys() for r in base]; known={r['playlist_id'] for r in base}
    for f in ('plan.json','extension_plan.json'):
        from scripts.collection.collect import ident
        known.update(ident(u) for u in read(FRESH/f)['urls'])
    known.update(r['requested_id'] for r in lines(OUT/'observations.jsonl'))
    for r in read(FRESH/'scores_extended.json')['rows']: sets.append(set(r['seeds']+r['targets']))
    for f in Path('source').rglob('*.jsonl'):
        if f.name=='test.jsonl': known.update(r['playlist_id'] for r in lines(f) if 'playlist_id' in r)
    archived=lines(Path('source/collected.jsonl'))
    archived.sort(key=lambda r:hashlib.sha256(('viemuse-retrospective:'+r['playlist_id']).encode()).digest())
    queries=[]; rejected=Counter()
    for r in archived:
        pid=r['playlist_id']
        if pid in known: rejected['known_id']+=1; continue
        raw=[t['track_id'] for t in r.get('tracks',[]) if 'track_id' in t]
        mapped={model.tracks[model.lookup[t]]['track_id'] for t in raw if t in model.lookup} & ix.keys()
        if len(mapped)<4: rejected['too_few']+=1; continue
        if any(s and len(s&mapped)/len(s|mapped)>=.9 for s in sets): rejected['near_duplicate']+=1; continue
        seq=ordered(mapped,'retrospective:'+pid)
        queries.append(dict(id=pid,seeds=seq[:3],targets=seq[3:])); sets.append(mapped); known.add(pid)
    planned=dict(scope='Retrospective archived Zing playlists, previously collected; not a new independent test.',
        selection='Fixed hash ordering, >=4 catalog tracks, Jaccard <0.9 against known playlists and earlier selections.',
        rejected=dict(rejected),queries=queries)
    if plan.exists():
        assert read(plan)==planned, 'Frozen plan differs'
    else: write(plan,planned)
    old=MusicRecommender(legacy=True); fusion=HybridRRF(model.ids,[]); rows=[]
    for q in queries:
        seeds,targets=q['seeds'],q['targets']; ranked=[t for t,_ in model.rank(seeds)]
        lists=[top_100(((t,v) for t,v in fn(seeds) if t in model.catalog),seeds,model.catalog) for fn in old.lyric_sources]
        prev=[t for t,_ in model.multimodal.mmr.rerank(fusion.fuse(lists,old.rrf_k),old.mmr_lambda)]
        rows.append(dict(id=q['id'],ndcg10=ndcg_at_k(ranked,targets,10),recall100=recall_at_k(ranked,targets,100),
          previous_ndcg10=ndcg_at_k(prev,targets,10),previous_recall100=recall_at_k(prev,targets,100),
          cold_targets=int(sum(support[ix[t]]==0 for t in targets))))
    metrics={}
    if rows:
        for k in ('ndcg10','recall100'):
            a=[r[k] for r in rows]; b=[r['previous_'+k] for r in rows]
            metrics[k]=dict(viemuse=float(np.mean(a)),previous=float(np.mean(b)),paired=paired(a,b))
    write(result,dict(queries=len(rows),cold_queries=sum(bool(r['cold_targets']) for r in rows),
                      metrics=metrics,rows=rows,scope='Exploratory retrospective supplement; prior exposure cannot be ruled out.'))
    print('Retrospective',len(rows),metrics,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
