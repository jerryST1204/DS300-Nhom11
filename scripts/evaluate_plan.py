"""Run cold-start and Lyrics ablation on the current fixed catalog and splits."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from assistant.score_relevance import paired
from load_data import load_catalog, load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from recommendation.models.popularity import MostPopular
from recommendation.recommender import MusicRecommender
from scripts.lyrics_weights_validation import weighted_content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with threadpool_limits(limits=1, user_api='blas'):
        model = MusicRecommender()
        tracks, vectors, masks = load_catalog()
        ids = model.ids
        matrices, _, queries = load_split()
        freq = matrices['train'].getnnz(axis=0)
        index = model.lookup
        content = ContentCosine(ids, {k: vectors[k] for k in ('emotion', 'summary', 'lyrics')},
                                {k: masks[k] for k in ('emotion', 'summary', 'lyrics')})
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        fusion = HybridRRF(ids, [])
        pop = MostPopular(matrices['train'], ids)
        names = ['Most Popular', 'Item-KNN', 'Implicit ALS', 'Content Cosine',
                 'Two-Tower', 'RRF', 'RRF + MMR']
        bounds = [(0, 1), (1, 3), (3, 10), (10, float('inf'))]
        cold = {}
        ablation = []
        for q in queries:
            seeds, targets = q['seed_ids'], q['target_ids']
            lists = [top_100(fn(seeds), seeds, model.catalog)
                     for fn in (pop.recommend, *model.lyric_sources)]
            fused = fusion.fuse(lists[1:], model.rrf_k)
            rankings = [[r['track_id'] for r in rows] for rows in lists]
            rankings += [[t for t, _ in rows] for rows in (fused, mmr.rerank(fused, model.mmr_lambda))]
            split = q['split']
            groups = cold.setdefault(split, {str(lo): {'queries': 0, 'targets': 0,
                                      'scores': {n: [] for n in names}} for lo, _ in bounds})
            for lo, hi in bounds:
                relevant = [t for t in targets if lo <= freq[index[t]] < hi]
                if not relevant:
                    continue
                g = groups[str(lo)]
                g['queries'] += 1
                g['targets'] += len(relevant)
                for name, rank in zip(names, rankings, strict=True):
                    g['scores'][name].append(recall_at_k(rank, relevant, 100))
            if split == 'val':
                row = {'playlist_id': q['playlist_id'], 'seed_lyrics': sum(bool(masks['lyrics'][index[t]]) for t in seeds), 'scores': {}}
                for w in (0., .1, .2, .3):
                    co = top_100(weighted_content(content, w, seeds), seeds, model.catalog)
                    mixed = fusion.fuse([lists[1], lists[2], co, lists[4]], model.rrf_k)
                    rank = [t for t, _ in mmr.rerank(mixed, model.mmr_lambda)]
                    row['scores'][str(w)] = [ndcg_at_k(rank, targets, 10), recall_at_k(rank, targets, 100)]
                ablation.append(row)
        for groups in cold.values():
            for group in groups.values():
                group['recall100'] = {n: float(np.mean(v)) if v else None for n, v in group.pop('scores').items()}
        weights = {}
        for group in ('all', 0, 1, 2, 3):
            rows = ablation if group == 'all' else [r for r in ablation if r['seed_lyrics'] == group]
            if not rows:
                continue
            weights[str(group)] = {'queries': len(rows), 'weights': {}}
            base = np.array([r['scores']['0.0'] for r in rows])
            for w in ('0.0', '0.1', '0.2', '0.3'):
                values = np.array([r['scores'][w] for r in rows])
                weights[str(group)]['weights'][w] = {
                    metric: {'mean': float(values[:, i].mean()), 'minus_zero': paired(values[:, i], base[:, i])}
                    for i, metric in enumerate(('ndcg10', 'recall100'))}
        result = {'protocol': 'Cold groups by number of train playlists per target; macro over eligible playlists. '
                  'Lyrics ablation on validation only, fixed models and full catalog.',
                  'cold_start': cold, 'lyrics_validation': weights}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
