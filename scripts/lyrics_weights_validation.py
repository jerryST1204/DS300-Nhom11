"""Compare fixed Lyrics weights on validation only, grouped by seed coverage."""
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (0.0, 0.1, 0.2, 0.3)


def weighted_content(content, weight, seeds):
    indices = np.array([content.index[t] for t in seeds], dtype=int)
    total = np.zeros(len(content.track_ids), dtype=np.float64)
    denominator = np.zeros_like(total)
    for feature, w in [('emotion', (1-weight)/2), ('summary', (1-weight)/2), ('lyrics', weight)]:
        values, valid = content.features[feature]
        available = indices[valid[indices]]
        if w == 0 or not len(available):
            continue
        scores = values @ values[available].mean(axis=0)
        total[valid] += w * scores[valid]
        denominator[valid] += w
    active = np.flatnonzero(denominator > 0)
    total[active] /= denominator[active]
    order = active[np.argsort(-total[active], kind='stable')]
    return ((content.track_ids[i], float(total[i])) for i in order)


def main():
    out = ROOT/'reports/lyrics_comparison/weights_validation.json'
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    index = {t:i for i,t in enumerate(ids)}
    queries = [q for q in load_split()[2] if q['split'] == 'val']
    warm = load_split('warm')[0]['train']
    with np.load(ROOT/'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    rows = []
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(warm, ids)
        tower = TwoTower.load(ROOT/cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        for q in queries:
            seeds = q['seed_ids']
            # Reuse unchanged collaborative and tower rankings across weights.
            kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), seeds, index)
            al = top_100(als.recommend(seeds), seeds, index)
            tw = top_100(tower.recommend(seeds), seeds, index)
            hybrid = HybridRRF(ids, [])
            row = dict(playlist_id=q['playlist_id'], seed_lyrics=sum(int(masks['lyrics'][index[t]]) for t in seeds),
                       metrics={})
            for w in WEIGHTS:
                start = perf_counter()
                co = top_100(weighted_content(content, w, seeds), seeds, index)
                lists = ([dict(r) for r in rows_] for rows_ in (kn, al, co, tw))
                fused = hybrid.fuse(lists, cfg['m5']['best_k'])
                ranked = mmr.rerank(fused, cfg['m6']['lambda'])
                elapsed = (perf_counter()-start)*1000
                result = {}
                for model, ranking in [('content', [r['track_id'] for r in co]),
                                       ('rrf_mmr', [t for t,_ in ranked])]:
                    result[model] = dict(ndcg10=ndcg_at_k(ranking,q['target_ids'],10),
                                         recall100=recall_at_k(ranking,q['target_ids'],100))
                result['content_fusion_ms'] = elapsed
                row['metrics'][str(w)] = result
            rows.append(row)
        print('Scored', len(rows), 'validation queries', flush=True)
    groups = {}
    for group in ('all', 0, 1, 2, 3):
        subset = rows if group == 'all' else [r for r in rows if r['seed_lyrics'] == group]
        if not subset:
            continue
        stats = {}
        for w in WEIGHTS:
            key = str(w)
            stats[key] = {}
            for model in ('content','rrf_mmr'):
                stats[key][model] = {}
                for metric in ('ndcg10','recall100'):
                    values = [r['metrics'][key][model][metric] for r in subset]
                    baseline = [r['metrics']['0.0'][model][metric] for r in subset]
                    stats[key][model][metric] = dict(mean=float(np.mean(values)), minus_zero=paired(values, baseline))
            stats[key]['content_fusion_ms'] = float(np.mean([r['metrics'][key]['content_fusion_ms'] for r in subset]))
        groups[str(group)] = dict(queries=len(subset), weights=stats)
    # Select by whole-validation RRF+MMR NDCG, then Recall; smaller weight wins ties.
    overall = groups['all']['weights']
    best = max(WEIGHTS, key=lambda w: (overall[str(w)]['rrf_mmr']['ndcg10']['mean'],
                                        overall[str(w)]['rrf_mmr']['recall100']['mean'], -w))
    result = dict(protocol='Validation only; full catalog; equal remaining weight for Emotion and Summary; missing features renormalized. Timing excludes cached collaborative/tower retrieval.',
                  selected_weight=best, groups=groups, rows=rows)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('Selected weight', best, flush=True)


if __name__ == '__main__':
    main()
