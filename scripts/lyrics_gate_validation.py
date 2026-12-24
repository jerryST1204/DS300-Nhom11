"""Compare fixed and availability-gated Lyrics policies on validation only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from scripts.lyrics_weights_validation import weighted_content
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'reports/lyrics_comparison/gate_validation.json'
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    index = {t:i for i,t in enumerate(ids)}
    queries = [q for q in load_split()[2] if q['split'] == 'val']
    with np.load(ROOT/'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    rows = []
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        tower = TwoTower.load(ROOT/cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        fusion = HybridRRF(ids, [])
        for q in queries:
            seeds = q['seed_ids']
            count = sum(int(masks['lyrics'][index[t]]) for t in seeds)
            kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), seeds, index)
            al = top_100(als.recommend(seeds), seeds, index)
            tw = top_100(tower.recommend(seeds), seeds, index)
            row = dict(playlist_id=q['playlist_id'], seed_lyrics=count, metrics={})
            for weight in (0, .1):
                co = top_100(weighted_content(content, weight, seeds), seeds, index)
                ranked = fusion.fuse(([dict(r) for r in part] for part in (kn, al, co, tw)), cfg['m5']['best_k'])
                ranked = [t for t,_ in mmr.rerank(ranked, cfg['m6']['lambda'])]
                row['metrics'][str(weight)] = dict(ndcg10=ndcg_at_k(ranked,q['target_ids'],10),
                                                   recall100=recall_at_k(ranked,q['target_ids'],100))
            row['metrics']['gate'] = row['metrics']['0.1' if count >= 2 else '0']
            rows.append(row)
    groups = {}
    for n in ('all', 0, 1, 2, 3):
        subset = rows if n == 'all' else [r for r in rows if r['seed_lyrics'] == n]
        if not subset:
            continue
        stats = {}
        for policy in ('0','0.1','gate'):
            stats[policy] = {}
            for metric in ('ndcg10','recall100'):
                a = [r['metrics'][policy][metric] for r in subset]
                b = [r['metrics']['0'][metric] for r in subset]
                stats[policy][metric] = dict(mean=float(np.mean(a)), minus_off=paired(a,b))
        groups[str(n)] = dict(queries=len(subset), policies=stats)
    result = dict(protocol='Validation only. Gate uses 10% when at least 2 of 3 seeds have lyrics, otherwise 0%. Full catalog. Same models and parameters.', groups=groups, rows=rows)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    for n,d in groups.items():
        print(n, d['queries'], {p:round(v['ndcg10']['mean'],6) for p,v in d['policies'].items()}, flush=True)


if __name__ == '__main__':
    main()
