"""Score frozen public playlists without changing model parameters."""
import json, hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_catalog, song_index
from recommendation.recommender import MusicRecommender
from recommendation.evaluator import ndcg_at_k, recall_at_k
from assistant.score_relevance import paired

ROOT=Path('reports/final_12k/fresh')

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--extended', action='store_true')
    args=parser.parse_args()
    plan=json.loads((ROOT/'plan.json').read_text())
    observations=[json.loads(l) for l in (ROOT/'observations.jsonl').read_text(encoding='utf8').splitlines()]
    if args.extended:
        extra=json.loads((ROOT/'extension_plan.json').read_text())
        more=[json.loads(l) for l in (ROOT/'extension_observations.jsonl').read_text(encoding='utf8').splitlines()]
        plan['urls']+=extra['urls']
        observations+=more
    assert len({r['requested_id'] for r in observations})==len(observations)
    tracks,_,_=load_catalog()
    lookup=song_index(tracks)
    model=MusicRecommender()
    old=MusicRecommender(legacy=True)
    allowed=model.catalog
    from recommendation.models.hybrid_rrf import HybridRRF
    from recommendation.models.mmr import MMR
    fusion=HybridRRF(model.ids,[])
    mmr=MMR(model.ids,model.multimodal.features['emotion'][0][model.multimodal.ix],np.ones(len(model.ids),bool))
    prior=[]
    for line in Path('data/processed/playlists.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        prior.append({tracks[lookup[t]]['track_id'] for t in r['track_ids'] if t in lookup} & allowed)
    rows=[]; rejected={}
    for observation in observations:
        r=observation['playlist']
        if not r:
            rejected['not_parsed_or_out_of_scope']=rejected.get('not_parsed_or_out_of_scope',0)+1
            continue
        ids=list(dict.fromkeys(tracks[lookup[t]]['track_id'] for t in r['track_ids'] if t in lookup))
        ids=[t for t in ids if t in allowed]
        if len(ids)<4:
            rejected['too_few']=rejected.get('too_few',0)+1
            continue
        s=set(ids)
        if any(len(s & p)/len(s | p)>=.9 for p in prior if p):
            rejected['near_duplicate']=rejected.get('near_duplicate',0)+1
            continue
        # Hash order makes seeds independent of the source ordering.
        ordered=sorted(ids,key=lambda t:hashlib.sha256((observation['requested_id']+':'+t).encode()).digest())
        seeds,targets=ordered[:3],ordered[3:]
        v7lists=[]
        from recommendation.evaluator import top_100
        for fn in old.lyric_sources:
            v7lists.append(top_100(((t,v) for t,v in fn(seeds) if t in allowed),seeds,allowed))
        v7=mmr.rerank(fusion.fuse(v7lists,old.rrf_k),old.mmr_lambda)
        new=model.rank(seeds)
        ranks=[[t for t,_ in v] for v in (v7,new)]
        rows.append(dict(id=observation['requested_id'],seeds=seeds,targets=targets,
                    scores=[[ndcg_at_k(v,targets,10),recall_at_k(v,targets,100)] for v in ranks]))
        prior.append(s)
    report=dict(planned=len(plan['urls']),checked=len(observations),accepted=len(rows),rejected=rejected,
                scope='Fresh public Zing playlists; same platform and catalog, frozen settings. Not listener ratings.',rows=rows)
    if rows:
        a,b=np.array([r['scores'] for r in rows]).transpose(1,0,2)
        report.update(v7=dict(zip(('ndcg10','recall100'),a.mean(0).tolist())),
                      viemuse=dict(zip(('ndcg10','recall100'),b.mean(0).tolist())),
                      paired={k:paired(b[:,i],a[:,i]) for i,k in enumerate(('ndcg10','recall100'))})
    (ROOT/('scores_extended.json' if args.extended else 'scores.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print({k:v for k,v in report.items() if k!='rows'})

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
