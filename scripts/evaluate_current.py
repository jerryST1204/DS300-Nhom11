"""Evaluate the serving configuration without training or changing frozen splits."""
import argparse
import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from load_data import load_split, load_vectors
from recommendation.evaluator import score_queries
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.models.popularity import MostPopular
from recommendation.recommender import MusicRecommender
from recommendation.final_eval import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, help='New output directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1, user_api='blas'):
        model = MusicRecommender()
        ids = model.ids
        matrices, _, queries = load_split()
        embedding = load_vectors(ROOT / 'data/embeddings', 'emotion')
        import numpy as np
        mmr = MMR(ids, embedding, np.ones(len(ids), dtype=bool))
        fusion = HybridRRF(ids, model.lyric_sources)
        def fused(seeds):
            return fusion.recommend(seeds, model.rrf_k)
        def reranked(seeds):
            return mmr.rerank(fused(seeds), model.mmr_lambda)
        methods = [MostPopular(matrices['train'], ids).recommend, *model.lyric_sources,
                   fused, reranked]
        names = ['Most Popular', 'Item-KNN', 'Implicit ALS', 'Content Cosine',
                 'Two-Tower', 'Reciprocal Rank Fusion', 'RRF + MMR']
        result = {'manifest_sha256': hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest(),
                  'protocol': 'Fixed serving configuration; previously inspected playlist splits',
                  'splits': {}}
        for split in ('val', 'test'):
            subset = [q for q in queries if q['split'] == split]
            result['splits'][split] = {
                name: score_queries(fn, subset, ids, diversity=mmr.diversity_at_10 if i >= 5 else None)
                for i, (name, fn) in enumerate(zip(names, methods, strict=True))}
            print('Completed', split, flush=True)
    (args.output/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
