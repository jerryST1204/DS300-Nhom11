"""Compare pre-merge and merged Lyrics with fixed Zing-only model settings."""
import argparse
import json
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


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--before', type=Path, required=True, help='Backup directory from the merge')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = read(ROOT / 'reports/zing_only/config.json')['settings']
    weight = read(ROOT / 'reports/lyrics_comparison/serving.json')['lyrics_weight']
    assert weight == .1
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    index = {t: i for i, t in enumerate(ids)}
    old_ids = read(args.before / 'lyrics_track_ids.json')
    old_ix = np.array([index[t] for t in old_ids])
    old_matrix = np.load(args.before / 'lyrics.npy', mmap_mode='r')
    assert old_matrix.shape == (len(old_ids), 1024)
    current_ids = read(ROOT / 'data/embeddings/lyrics_track_ids.json')
    current_ix = np.array([index[t] for t in current_ids])
    assert len(set(current_ids)) == len(current_ids) and set(old_ids) <= set(current_ids)
    assert np.array_equal(vectors['lyrics'][old_ix], old_matrix)
    old_set = set(old_ids)
    new_ix = np.array([index[t] for t in current_ids if t not in old_set])
    with np.load(ROOT / 'reports/zing_only/als.npz') as saved:
        assert np.array_equal(saved['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    queries = load_split()[2]
    results = {}
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        tower = TwoTower.load(ROOT / cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, {k: vectors[k] for k in ('emotion', 'summary', 'lyrics')},
                                {k: masks[k] for k in ('emotion', 'summary', 'lyrics')})
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        lyric_values, current_mask = content.features['lyrics']
        old_mask = np.zeros(len(ids), dtype=bool)
        old_mask[old_ix] = True
        variants = {'none': (0., old_mask), 'before': (weight, old_mask),
                    'merged': (weight, current_mask)}
        fusion = HybridRRF(ids, [])
        for split in ('val', 'test'):
            rows = []
            for q in (q for q in queries if q['split'] == split):
                seeds = q['seed_ids']
                ix = np.array([index[t] for t in seeds])
                kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), seeds, index)
                al = top_100(als.recommend(seeds), seeds, index)
                tw = top_100(tower.recommend(seeds), seeds, index)
                base, den = np.zeros(len(ids)), np.zeros(len(ids))
                for name in ('emotion', 'summary'):
                    values, valid = content.features[name]
                    available = ix[valid[ix]]
                    if len(available):
                        base[valid] += (values @ values[available].mean(axis=0))[valid] * .5
                        den[valid] += .5
                row = {'new_seeds': int(np.isin(ix, new_ix).sum()), 'metrics': {}}
                for name, (w, mask) in variants.items():
                    total, counts = base * (1-w), den * (1-w)
                    available = ix[mask[ix]]
                    if w and len(available):
                        active = np.flatnonzero(mask)
                        total[active] += w * (lyric_values[active] @ lyric_values[available].mean(axis=0))
                        counts[active] += w
                    active = np.flatnonzero(counts)
                    total[active] /= counts[active]
                    order = active[np.argsort(-total[active], kind='stable')]
                    co = top_100(((ids[i], float(total[i])) for i in order), seeds, index)
                    fused = fusion.fuse(([dict(r) for r in part] for part in (kn, al, co, tw)),
                                        cfg['m5']['best_k'])
                    ranked = [t for t, _ in mmr.rerank(fused, cfg['m6']['lambda'])]
                    row['metrics'][name] = {
                        model: {'ndcg10': ndcg_at_k(rank, q['target_ids'], 10),
                                'recall100': recall_at_k(rank, q['target_ids'], 100)}
                        for model, rank in [('content', [r['track_id'] for r in co]), ('rrf_mmr', ranked)]}
                    row['metrics'][name]['ranking'] = ranked
                rows.append(row)
            summary = {}
            for name in variants:
                summary[name] = {}
                for model in ('content', 'rrf_mmr'):
                    summary[name][model] = {
                        metric: float(np.mean([r['metrics'][name][model][metric] for r in rows]))
                        for metric in ('ndcg10', 'recall100')}
                summary[name]['rrf_mmr']['coverage100'] = len({
                    t for r in rows for t in r['metrics'][name]['ranking']}) / len(ids)
            differences = {}
            for baseline in ('none', 'before'):
                differences[baseline] = {
                    model: {metric: paired([r['metrics']['merged'][model][metric] for r in rows],
                                           [r['metrics'][baseline][model][metric] for r in rows])
                            for metric in ('ndcg10', 'recall100')}
                    for model in ('content', 'rrf_mmr')}
            results[split] = dict(queries=len(rows), queries_with_new_seed=sum(r['new_seeds'] > 0 for r in rows),
                                  summary=summary, merged_minus=differences)
            print(split, json.dumps(summary), flush=True)
    report = dict(catalog=len(ids), before_lyrics=len(old_ids), merged_lyrics=len(current_ids),
                  lyrics_weight=weight, protocol='Fixed Zing-only models, same queries and catalog; test previously inspected, exploratory.',
                  splits=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
