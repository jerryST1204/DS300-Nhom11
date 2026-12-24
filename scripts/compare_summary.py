"""Compare fixed Summary variants on validation, then replay the inspected test."""
import json
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split, load_vectors
from recommendation.evaluator import score_queries
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/summary_comparison'
OLD = ROOT / '.work/pre_summary_install'
VARIANTS = ('none', 'old', 'new')


def write(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError('Comparison output exists; archive it before rerunning')
    cfg = json.loads((ROOT / 'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    matrices, _, queries = load_split()
    warm = load_split('warm')[0]['train']
    old = np.asarray(load_vectors(OLD, 'summary'))
    with np.load(OLD / 'masks.npz') as m:
        old_mask = m['summary']
    with np.load(ROOT / 'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, {t:i for i,t in enumerate(ids)}, cfg['m2']['settings']['alpha']
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(warm, ids)
        tower = TwoTower.load(ROOT / cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        models = {}
        for variant in VARIANTS:
            v, m = dict(vectors), dict(masks)
            features = ['emotion', 'lyrics']
            if variant == 'old':
                v['summary'], m['summary'] = old, old_mask
            if variant != 'none':
                features.append('summary')
            content = ContentCosine(ids, v, m)
            content_fn = partial(content.recommend, features=features)
            hybrid = HybridRRF(ids, [partial(knn.recommend, k=cfg['m1']['best_k']),
                                     als.recommend, content_fn, tower.recommend])
            def fused(seeds, h=hybrid):
                return h.recommend(seeds, k=cfg['m5']['best_k'])
            def reranked(seeds, f=fused):
                return mmr.rerank(f(seeds), cfg['m6']['lambda'])
            models[variant] = dict(content=content_fn, rrf=fused, rrf_mmr=reranked)

        def evaluate(split):
            subset = [q for q in queries if q['split'] == split]
            result = {}
            for variant, methods in models.items():
                result[variant] = {}
                for name, fn in methods.items():
                    print(split, variant, name, flush=True)
                    result[variant][name] = score_queries(fn, subset, ids,
                        diversity=mmr.diversity_at_10 if name != 'content' else None)
            return result

        val = evaluate('val')
        write('validation.json', val)
        # Predeclared selection: highest RRF+MMR NDCG@10, then Recall@100;
        # prefer simpler baseline on exact ties.
        chosen = max(VARIANTS, key=lambda v: (val[v]['rrf_mmr']['ndcg@10'],
                                               val[v]['rrf_mmr']['recall@100']))
        write('selection.json', dict(selected=chosen, criterion='Validation RRF+MMR NDCG@10, then Recall@100; ties prefer none, old, new',
                                     test_status='Previously inspected test; repeat comparison'))
        write('test.json', evaluate('test'))
    print('Selected:', chosen, flush=True)


if __name__ == '__main__':
    main()
