"""Evaluate audio cosine with the merged Lyrics catalog and fixed recommendation models."""
import argparse
import json
from pathlib import Path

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
WEIGHTS = (0., .05, .10, .20, .30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads((ROOT / 'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    index = {t: i for i, t in enumerate(ids)}
    assert int(masks['audio'].sum()) == 4880
    assert int(masks['lyrics'].sum()) == 14594
    with np.load(ROOT / 'reports/zing_only/als.npz') as saved:
        assert np.array_equal(saved['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    queries = load_split()[2]
    output = {}
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        tower = TwoTower.load(ROOT / cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, {k: vectors[k] for k in ('emotion','summary','lyrics','audio')},
                                {k: masks[k] for k in ('emotion','summary','lyrics','audio')})
        mmr, fusion = MMR(ids, vectors['emotion'], masks['emotion']), HybridRRF(ids, [])

        def evaluate(split, weights):
            rows = {w: [] for w in weights}
            for q in (q for q in queries if q['split'] == split):
                seeds = q['seed_ids']
                ix = np.array([index[t] for t in seeds])
                kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), seeds, index)
                al = top_100(als.recommend(seeds), seeds, index)
                tw = top_100(tower.recommend(seeds), seeds, index)
                scores = {}
                for name, (values, valid) in content.features.items():
                    available = ix[valid[ix]]
                    if len(available):
                        scores[name] = (values @ values[available].mean(axis=0), valid)
                for w in weights:
                    total, den = np.zeros(len(ids)), np.zeros(len(ids))
                    for name, weight in [('emotion', .45*(1-w)), ('summary', .45*(1-w)),
                                         ('lyrics', .10*(1-w)), ('audio', w)]:
                        if weight and name in scores:
                            s, valid = scores[name]
                            total[valid] += weight * s[valid]
                            den[valid] += weight
                    active = np.flatnonzero(den)
                    total[active] /= den[active]
                    order = active[np.argsort(-total[active], kind='stable')]
                    co = top_100(((ids[i], float(total[i])) for i in order), seeds, index)
                    fused = fusion.fuse(([dict(r) for r in part] for part in (kn, al, co, tw)),
                                        cfg['m5']['best_k'])
                    final = [t for t, _ in mmr.rerank(fused, cfg['m6']['lambda'])]
                    row = {'audio_seed': 'audio' in scores}
                    for model, ranking in [('content', [r['track_id'] for r in co]), ('rrf_mmr', final)]:
                        row[model] = dict(ndcg10=ndcg_at_k(ranking, q['target_ids'], 10),
                                          recall100=recall_at_k(ranking, q['target_ids'], 100))
                    row['ranking'] = final
                    rows[w].append(row)
            summary = {}
            for w in weights:
                group = rows[w]
                summary[str(w)] = dict(queries=len(group), audio_seed_queries=sum(r['audio_seed'] for r in group))
                for model in ('content','rrf_mmr'):
                    summary[str(w)][model] = {
                        metric: float(np.mean([r[model][metric] for r in group]))
                        for metric in ('ndcg10','recall100')}
                    summary[str(w)][model]['minus_zero'] = {
                        metric: paired([r[model][metric] for r in group],
                                       [r[model][metric] for r in rows[0.]])
                        for metric in ('ndcg10','recall100')}
                summary[str(w)]['rrf_mmr']['coverage100'] = len({t for r in group for t in r['ranking']}) / len(ids)
            print(split, {w: (v['content']['ndcg10'], v['rrf_mmr']['ndcg10']) for w,v in summary.items()}, flush=True)
            return summary

        val = evaluate('val', WEIGHTS)
        def key(w):
            v = val[str(w)]['rrf_mmr']
            return (v['ndcg10'], v['recall100'], -w)
        best = max(WEIGHTS, key=key)
        best_nonzero = max(WEIGHTS[1:], key=key)
        test = evaluate('test', sorted({0., best, best_nonzero}))
    output = dict(catalog=len(ids), audio=int(masks['audio'].sum()), lyrics=int(masks['lyrics'].sum()),
                  protocol='Fixed models, full catalog, 0.45/0.45/0.10 text weights scaled by 1-audio weight; '
                           'renormalize available features. Select on validation RRF+MMR NDCG@10, '
                           'then Recall@100. Test previously inspected, exploratory.',
                  selected_audio_weight=best, best_nonzero_on_validation=best_nonzero,
                  validation=val, test=test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print('Saved', args.output, 'selected', best, flush=True)


if __name__ == '__main__':
    main()
