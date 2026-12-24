"""Compare one-seed and three-seed playlist queries with fixed audio weights."""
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
WEIGHTS = (0., .05, .1)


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
    queries = load_split()[2]
    with np.load(ROOT / 'reports/zing_only/als.npz') as saved:
        assert np.array_equal(saved['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    result = {}
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        tower = TwoTower.load(ROOT / cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, {k: vectors[k] for k in ('emotion','summary','lyrics','audio')},
                                {k: masks[k] for k in ('emotion','summary','lyrics','audio')})
        mmr, fusion = MMR(ids, vectors['emotion'], masks['emotion']), HybridRRF(ids, [])
        for split in ('val', 'test'):
            rows = []
            for q in (q for q in queries if q['split'] == split):
                original = q['seed_ids']
                assert len(original) == 3 and not set(original) & set(q['target_ids'])
                excluded = q['excluded_ids']
                outcomes = {}
                # Keep all original seeds excluded in both settings so targets remain identical.
                for label, seeds in [('three', original)] + [('single', [t]) for t in original]:
                    ix = np.array([index[t] for t in seeds])
                    kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), excluded, index)
                    al = top_100(als.recommend(seeds), excluded, index)
                    tw = top_100(tower.recommend(seeds), excluded, index)
                    scores = {}
                    for name, (values, valid) in content.features.items():
                        available = ix[valid[ix]]
                        if len(available):
                            scores[name] = (values @ values[available].mean(axis=0), valid)
                    for w in WEIGHTS:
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
                        co = top_100(((ids[i], float(total[i])) for i in order), excluded, index)
                        fused = fusion.fuse(([dict(r) for r in part] for part in (kn, al, co, tw)),
                                            cfg['m5']['best_k'])
                        ranked = [t for t, _ in mmr.rerank(fused, cfg['m6']['lambda'])]
                        for model, ranking in [('content', [r['track_id'] for r in co]), ('rrf_mmr', ranked)]:
                            for metric, value in [('ndcg10', ndcg_at_k(ranking, q['target_ids'], 10)),
                                                  ('recall100', recall_at_k(ranking, q['target_ids'], 100))]:
                                outcomes.setdefault((label, str(w), model, metric), []).append(value)
                rows.append(outcomes)
            summary = {}
            for mode in ('single', 'three'):
                summary[mode] = {}
                for w in WEIGHTS:
                    summary[mode][str(w)] = {}
                    for model in ('content', 'rrf_mmr'):
                        metrics = {}
                        for metric in ('ndcg10', 'recall100'):
                            key = (mode, str(w), model, metric)
                            # Average the three single-seed outcomes within each playlist.
                            a = [float(np.mean(r[key])) for r in rows]
                            b = [float(np.mean(r[(mode, '0.0', model, metric)])) for r in rows]
                            metrics[metric] = dict(mean=float(np.mean(a)), minus_zero=paired(a, b))
                        summary[mode][str(w)][model] = metrics
            result[split] = dict(playlists=len(rows), summary=summary)
            print(split, {mode: {w: round(v['rrf_mmr']['ndcg10']['mean'], 6)
                                  for w, v in ws.items()} for mode, ws in summary.items()}, flush=True)
    report = dict(protocol='One vs three seeds. Single-seed results averaged within playlist. '
                  'Same held-out targets and excluded original seeds. Fixed models and full catalog. '
                  'Previously viewed splits, exploratory. Bootstrap resamples playlists.', results=result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
