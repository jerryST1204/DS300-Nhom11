"""Compare frozen V7 and active 12k on identical candidate and target sets."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.score_relevance import paired

def main():
    old=MusicRecommender(legacy=True)
    new=MusicRecommender()
    allowed=new.catalog
    mm=new.multimodal
    fusion=HybridRRF(new.ids,[])
    mmr=MMR(new.ids,mm.features['emotion'][0][mm.ix],np.ones(len(new.ids),bool))
    queries=[q for q in load_split()[2] if q['split']=='test'
             and set(q['seed_ids'])<=allowed and set(q['target_ids'])&allowed]
    def compare(queries):
      scores={name:[] for name in ('V7 restricted','VieMuse 12k')}
      for q in queries:
        s=q['seed_ids']; y=set(q['target_ids'])&allowed
        # Restrict each V7 source before taking its top 100 and fusing.
        lists=[top_100(((t,v) for t,v in fn(s) if t in allowed),s,allowed)
               for fn in old.lyric_sources]
        v7=mmr.rerank(fusion.fuse(lists,old.rrf_k),old.mmr_lambda)
        active=new.rank(s)
        for name,rows in [('V7 restricted',v7),('VieMuse 12k',active)]:
            ranked=[t for t,_ in rows]
            assert len(set(ranked))==100 and set(ranked)<=allowed and not set(ranked)&set(s)
            scores[name].append([ndcg_at_k(ranked,y,10),recall_at_k(ranked,y,100),hit_rate_at_k(ranked,y,10)])
      a,b=(np.array(scores[k]) for k in scores)
      return dict(queries=len(queries),metrics={
        k:dict(zip(('ndcg10','recall100','hit10'),np.mean(v,axis=0).tolist())) for k,v in scores.items()},
        paired_new_minus_old={k:paired(b[:,i],a[:,i]) for i,k in enumerate(('ndcg10','recall100','hit10'))})
    report=dict(**compare(queries),candidates=len(allowed),
        protocol='Same 53 previously inspected test queries, seeds, targets and candidate IDs. V7 trained on full data, each source restricted before fusion. Active 12k uses filtered training and checkpoint seed 42. Bootstrap paired over queries.')
    duplicates=json.loads(Path('reports/final_12k/duplicates.json').read_text())
    excluded={r['right'] for r in duplicates['train_test']+duplicates['val_test']}
    report['without_near_duplicates']=compare([q for q in queries if q['playlist_id'] not in excluded])
    report['excluded_near_duplicate_ids']=sorted(excluded)
    report['external_previously_inspected']={}
    for name in ('nct_holdout_v3','apple_holdout'):
        raw=json.loads((Path('source')/name/'queries.json').read_text(encoding='utf8'))
        eligible=[dict(seed_ids=q['seeds'],target_ids=q['targets']) for q in raw
                  if set(q['seeds'])<=allowed and set(q['targets'])&allowed]
        if eligible:
            report['external_previously_inspected'][name]=compare(eligible)
    out=Path('reports/experiment_12k/v7_comparison.json')
    out.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
