"""Replay fixed Lyrics weights on test; alternate order for latency measurements."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k
from recommendation.final_eval import build_models
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / 'reports/lyrics_comparison/test_weights_0_10.json'
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    serving = json.loads((ROOT/'reports/lyrics_comparison/serving.json').read_text(encoding='utf8'))
    assert serving['lyrics_weight'] == .1
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    index = set(ids)
    queries = [q for q in load_split()[2] if q['split'] == 'test']
    with np.load(ROOT/'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, {t:i for i,t in enumerate(ids)}, cfg['m2']['settings']['alpha']
    records = {str(w): [] for w in (0, .1)}
    timings = {str(w): [] for w in (0, .1)}
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        models = {}
        for w in (0, .1):
            built, _ = build_models(cfg, load_split()[0]['train'], ids, vectors, masks,
                                    collaborative=(knn, als), lyrics_weight=w)
            models[str(w)] = built['m6']
        for fn in models.values():
            top_100(fn(queries[0]['seed_ids']), queries[0]['excluded_ids'], index)
        for repeat in range(3):
            for i, q in enumerate(queries):
                order = ('0', '0.1') if (i+repeat)%2 == 0 else ('0.1', '0')
                for key in order:
                    start = perf_counter()
                    ranking = [r['track_id'] for r in top_100(models[key](q['seed_ids']), q['excluded_ids'], index)]
                    timings[key].append((perf_counter()-start)*1000)
                    if repeat == 0:
                        records[key].append(dict(playlist_id=q['playlist_id'], ranking=ranking,
                            ndcg10=ndcg_at_k(ranking,q['target_ids'],10),
                            recall100=recall_at_k(ranking,q['target_ids'],100)))
                    else:
                        assert ranking == records[key][i]['ranking'], 'Nondeterministic ranking'
    summary = {}
    for key, rows in records.items():
        covered = set(t for r in rows for t in r['ranking'])
        summary[key] = dict(ndcg10=float(np.mean([r['ndcg10'] for r in rows])),
            recall100=float(np.mean([r['recall100'] for r in rows])),
            coverage100=len(covered)/len(ids), unique_tracks=len(covered),
            mean_ms=float(np.mean(timings[key])), p95_ms=float(np.percentile(timings[key],95)),
            timing_samples=len(timings[key]))
    differences = {metric: paired([r[metric] for r in records['0.1']], [r[metric] for r in records['0']])
                   for metric in ('ndcg10','recall100')}
    result = dict(queries=len(queries), repeats=3, catalog_size=len(ids), summary=summary,
                  paired_10_minus_0=differences, rows=records, timings_ms=timings,
                  protocol='Full catalog RRF+MMR, single BLAS thread, warm-up, alternating order. Excludes model startup and NLU. Test previously inspected.')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','timings_ms')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
