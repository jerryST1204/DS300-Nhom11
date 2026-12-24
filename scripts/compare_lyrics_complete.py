"""Paired Lyrics ablation on identical queries with complete seed Lyrics."""
import json
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from assistant.score_relevance import paired
from scripts.compare_lyrics import ROOT
from load_data import load_catalog, load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower


def main():
    out = ROOT / 'reports/lyrics_comparison/complete_seeds.json'
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    index = {t:i for i,t in enumerate(ids)}
    queries = load_split()[2]
    warm = load_split('warm')[0]['train']
    with np.load(ROOT/'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(warm, ids)
        tower = TwoTower.load(ROOT/cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        methods = {}
        for name, features in [('off', ['emotion','summary']), ('on', ['emotion','summary','lyrics'])]:
            fn = partial(content.recommend, features=features)
            hybrid = HybridRRF(ids, [partial(knn.recommend, k=cfg['m1']['best_k']), als.recommend, fn, tower.recommend])
            def fused(seeds, h=hybrid):
                return h.recommend(seeds, k=cfg['m5']['best_k'])
            def reranked(seeds, f=fused):
                return mmr.rerank(f(seeds), cfg['m6']['lambda'])
            methods[name] = dict(content=fn, rrf_mmr=reranked)
        result = {}
        for split in ('val', 'test'):
            pool = [q for q in queries if q['split'] == split]
            selected = [q for q in pool if all(masks['lyrics'][index[t]] for t in q['seed_ids'])]
            rows = []
            for q in selected:
                row = dict(playlist_id=q['playlist_id'], targets=len(q['target_ids']),
                           targets_with_lyrics=sum(bool(masks['lyrics'][index[t]]) for t in q['target_ids']), metrics={})
                for name, models in methods.items():
                    row['metrics'][name] = {}
                    for model, fn in models.items():
                        ranked = [r['track_id'] for r in top_100(fn(q['seed_ids']), q['excluded_ids'], index)]
                        row['metrics'][name][model] = dict(ndcg10=ndcg_at_k(ranked,q['target_ids'],10),
                                                          recall100=recall_at_k(ranked,q['target_ids'],100))
                rows.append(row)
            if not rows:
                result[split] = dict(total=len(pool), selected=0)
                continue
            means, differences = {}, {}
            for model in ('content','rrf_mmr'):
                means[model] = {mode: {metric: float(np.mean([r['metrics'][mode][model][metric] for r in rows]))
                                      for metric in ('ndcg10','recall100')} for mode in ('off','on')}
                differences[model] = {metric: paired([r['metrics']['on'][model][metric] for r in rows],
                                                     [r['metrics']['off'][model][metric] for r in rows])
                                      for metric in ('ndcg10','recall100')}
            result[split] = dict(total=len(pool), selected=len(rows), means=means, paired_on_minus_off=differences,
                                 targets=sum(r['targets'] for r in rows),
                                 targets_with_lyrics=sum(r['targets_with_lyrics'] for r in rows), rows=rows)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    for split, d in result.items():
        print(split, d['selected'], d.get('means'), flush=True)


if __name__ == '__main__':
    main()
