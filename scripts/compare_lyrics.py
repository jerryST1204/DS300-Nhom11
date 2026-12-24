"""Evaluate Lyrics ablations with fixed models on validation and replay test."""
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.evaluator import top_100, ndcg_at_k, score_queries
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/lyrics_comparison'


def write(name, obj):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError('Archive existing comparison before rerunning')
    cfg = json.loads((ROOT / 'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    index = {t:i for i,t in enumerate(ids)}
    old_ids = json.loads((ROOT / '.work/pre_lyrics_install/lyrics_track_ids.json').read_text(encoding='utf8'))
    old_mask = np.zeros(len(ids), bool)
    old_mask[[index[t] for t in old_ids]] = True
    _, _, queries = load_split()
    warm = load_split('warm')[0]['train']
    with np.load(ROOT / 'reports/zing_only/als.npz') as saved:
        assert np.array_equal(saved['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(warm, ids)
        tower = TwoTower.load(ROOT / cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        old_content = ContentCosine.__new__(ContentCosine)
        old_content.index, old_content.track_ids = index, ids
        old_content.features = dict(content.features)
        old_content.features['lyrics'] = (content.features['lyrics'][0], old_mask)
        models = {}
        for variant, model, features in [('none', content, ['emotion', 'summary']),
                                         ('old', old_content, ['emotion', 'summary', 'lyrics']),
                                         ('expanded', content, ['emotion', 'summary', 'lyrics'])]:
            fn = partial(model.recommend, features=features)
            hybrid = HybridRRF(ids, [partial(knn.recommend, k=cfg['m1']['best_k']),
                                     als.recommend, fn, tower.recommend])
            def fused(seeds, h=hybrid):
                return h.recommend(seeds, k=cfg['m5']['best_k'])
            def reranked(seeds, f=fused):
                return mmr.rerank(f(seeds), cfg['m6']['lambda'])
            models[variant] = dict(content=fn, rrf=fused, rrf_mmr=reranked)

        def evaluate(split):
            subset = [q for q in queries if q['split'] == split]
            result, per_query = {}, {}
            for variant, methods in models.items():
                result[variant], per_query[variant] = {}, {}
                for name, fn in methods.items():
                    print(split, variant, name, flush=True)
                    scores = []
                    def recorded(seeds):
                        start = perf_counter()
                        rows = top_100(fn(seeds), seeds, index)
                        scores.append((rows, (perf_counter()-start)*1000))
                        return [(r['track_id'], r['score']) for r in rows]
                    # score_queries excludes the same seeds and handles all metric aggregation.
                    metrics = score_queries(recorded, subset, ids, diversity=mmr.diversity_at_10 if name != 'content' else None)
                    metrics['mean_latency_ms'] = float(np.mean([ms for _, ms in scores]))
                    result[variant][name] = metrics
                    per_query[variant][name] = [ndcg_at_k([r['track_id'] for r in rows], q['target_ids'], 10)
                                               for (rows, _), q in zip(scores, subset, strict=True)]
            intervals = {f'{a}_minus_{b}': {name: paired(per_query[a][name], per_query[b][name])
                         for name in ('content', 'rrf', 'rrf_mmr')}
                         for a,b in [('expanded','none'), ('expanded','old'), ('old','none')]}
            coverage = dict(queries=len(subset), seeds_with_lyrics=sum(masks['lyrics'][index[t]] for q in subset for t in q['seed_ids']),
                queries_with_lyrics=sum(any(masks['lyrics'][index[t]] for t in q['seed_ids']) for q in subset))
            return dict(metrics=result, ndcg10_paired_bootstrap=intervals, coverage={k:int(v) for k,v in coverage.items()})

        val = evaluate('val')
        write('validation.json', val)
        chosen = max(models, key=lambda v: val['metrics'][v]['rrf_mmr']['ndcg@10'])
        write('selection.json', dict(selected=chosen, criterion='Validation RRF+MMR NDCG@10; ties prefer none, old, expanded',
                                     test='Previously inspected; exploratory replay'))
        write('test.json', evaluate('test'))
        print('Selected:', chosen, flush=True)


if __name__ == '__main__':
    main()
