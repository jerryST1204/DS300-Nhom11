"""Paired VieMuse/current-vs-previous evaluation on reconstructed held-out queries."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.expand_evaluation_12k import OUT,read,write
from recommendation.recommender import MusicRecommender
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.evaluator import ndcg_at_k,recall_at_k,top_100
from assistant.score_relevance import paired

def main():
    dest=OUT/'paired_internal_supplement.json'
    if dest.exists(): raise FileExistsError(dest)
    supplements=read(OUT/'internal_supplement.json'); current=MusicRecommender(); previous=MusicRecommender(legacy=True); fusion=HybridRRF(current.ids,[]); rows={}
    for split,queries in supplements.items():
        values=[]
        for q in queries:
            seeds,targets=q['seed_ids'],q['target_ids']
            now=[t for t,_ in current.rank(seeds)]
            channels=[top_100(((t,s) for t,s in fn(seeds) if t in current.catalog),seeds,current.catalog) for fn in previous.lyric_sources]
            old=[t for t,_ in current.multimodal.mmr.rerank(fusion.fuse(channels,previous.rrf_k),previous.mmr_lambda)]
            values.append(dict(id=q['playlist_id'],ndcg10=[ndcg_at_k(now,targets,10),ndcg_at_k(old,targets,10)],
                               recall100=[recall_at_k(now,targets,100),recall_at_k(old,targets,100)]))
        rows[split]=dict(queries=len(values),viemuse_ndcg10=float(np.mean([v['ndcg10'][0] for v in values])),
           previous_ndcg10=float(np.mean([v['ndcg10'][1] for v in values])),
           viemuse_recall100=float(np.mean([v['recall100'][0] for v in values])),
           previous_recall100=float(np.mean([v['recall100'][1] for v in values])),
           paired_ndcg10=paired([v['ndcg10'][0] for v in values],[v['ndcg10'][1] for v in values]),
           paired_recall100=paired([v['recall100'][0] for v in values],[v['recall100'][1] for v in values]),rows=values)
        print(split,{k:v for k,v in rows[split].items() if k!='rows'},flush=True)
    write(dest,dict(scope='Exploratory paired comparison on reconstructed queries from original Validation/Test partitions; not new playlist sources.',batches=rows))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
