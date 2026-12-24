"""Evaluate Audio and Lyrics jointly on fixed playlist splits, without changing serving data."""
import argparse
import csv
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import AUDIO_COLUMNS, BASE, load_catalog, load_split, song_index
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from assistant.score_relevance import paired

ROOT = BASE.parent


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def merged_audio(tracks, input_dir, train):
    index = song_index(tracks)
    raw = np.zeros((len(tracks), len(AUDIO_COLUMNS)), dtype=np.float64)
    mask = np.zeros(len(tracks), dtype=bool)
    mapping = {r['zing_song_id']: r['track_id'] for r in read_csv(BASE/'processed/audio_ids.csv')}
    for r in read_csv(ROOT/'source/audio.csv'):
        if r['status'] != 'success' or r['zing_song_id'] not in mapping:
            continue
        i = index[mapping[r['zing_song_id']]]
        v = np.array([float(r[k]) for k in AUDIO_COLUMNS])
        if mask[i] or not np.isfinite(v).all() or not v.any():
            raise ValueError('Invalid or duplicate original audio')
        raw[i], mask[i] = v, True
    original = int(mask.sum())
    stats = {}
    for name in ('huan', 'huan_retry', 'phu', 'local'):
        path = (input_dir/(name+'.sqlite')).resolve()
        n = 0
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Invalid database '+name)
            for code, payload in db.execute("SELECT id,features FROM results WHERE status='success'"):
                v = np.array(json.loads(payload), dtype=float)
                if code not in index or v.shape != (len(AUDIO_COLUMNS),) or not np.isfinite(v).all() or not v.any():
                    raise ValueError('Invalid feature '+code)
                i = index[code]
                if mask[i]:
                    raise ValueError('Duplicate audio '+code)
                raw[i], mask[i] = v, True
                n += 1
        stats[name] = n
    fit = raw[mask & (train.getnnz(axis=0) > 0)]
    if not len(fit):
        raise ValueError('No train audio')
    scale = fit.std(axis=0)
    scale[scale == 0] = 1
    scaled = (raw[mask] - fit.mean(axis=0)) / scale
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError('Zero standardized audio')
    raw[mask] = scaled / norm
    return raw.astype(np.float32), mask, dict(original=original, added=stats, total=int(mask.sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    index = {t:i for i,t in enumerate(ids)}
    split, _, queries = load_split()
    vectors['audio'], masks['audio'], audio_info = merged_audio(tracks, args.inputs, split['train'])
    with np.load(ROOT/'reports/zing_only/als.npz') as saved:
        assert np.array_equal(saved['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = saved['songs'], saved['base'], saved['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    variants = {'text_only': (0., 0.), 'lyrics': (.1, 0.), 'audio': (0., .1), 'audio_lyrics': (.1, .1)}
    output = {}
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(load_split('warm')[0]['train'], ids)
        tower = TwoTower.load(ROOT/cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        mmr, fusion = MMR(ids, vectors['emotion'], masks['emotion']), HybridRRF(ids, [])
        for split_name in ('val', 'test'):
            results = {name: [] for name in variants}
            for q in (q for q in queries if q['split'] == split_name):
                seeds, excluded = q['seed_ids'], q['excluded_ids']
                ix = np.array([index[t] for t in seeds])
                kn = top_100(knn.recommend(seeds, cfg['m1']['best_k']), excluded, index)
                al = top_100(als.recommend(seeds), excluded, index)
                tw = top_100(tower.recommend(seeds), excluded, index)
                scores = {}
                for name, (values, valid) in content.features.items():
                    available = ix[valid[ix]]
                    if len(available):
                        scores[name] = (values @ values[available].mean(axis=0), valid)
                for name, (lw, aw) in variants.items():
                    weights = dict(emotion=(1-lw)*(1-aw)/2, summary=(1-lw)*(1-aw)/2,
                                   lyrics=lw*(1-aw), audio=aw)
                    total, den = np.zeros(len(ids)), np.zeros(len(ids))
                    for feature, weight in weights.items():
                        if weight and feature in scores:
                            s, valid = scores[feature]
                            total[valid] += weight*s[valid]
                            den[valid] += weight
                    active = np.flatnonzero(den > 0)
                    total[active] /= den[active]
                    order = active[np.argsort(-total[active], kind='stable')]
                    co = top_100(((ids[i], float(total[i])) for i in order), excluded, index)
                    fused = fusion.fuse(([dict(r) for r in part] for part in (kn, al, co, tw)), cfg['m5']['best_k'])
                    final = [t for t, _ in mmr.rerank(fused, cfg['m6']['lambda'])]
                    results[name].append(dict(content=[r['track_id'] for r in co], hybrid=final,
                        targets=q['target_ids'], audio_seed=bool('audio' in scores), lyrics_seed=bool('lyrics' in scores)))
            summary = {}
            for name, rows in results.items():
                summary[name] = dict(queries=len(rows), audio_seed_queries=sum(r['audio_seed'] for r in rows),
                                     lyrics_seed_queries=sum(r['lyrics_seed'] for r in rows))
                for model in ('content', 'hybrid'):
                    summary[name][model] = dict(
                        ndcg10=float(np.mean([ndcg_at_k(r[model], r['targets'], 10) for r in rows])),
                        recall100=float(np.mean([recall_at_k(r[model], r['targets'], 100) for r in rows])),
                        coverage100=len({t for r in rows for t in r[model]})/len(ids))
            differences = {}
            for name, baseline in [('lyrics','text_only'), ('audio','text_only'),
                                   ('audio_lyrics','lyrics'), ('audio_lyrics','text_only')]:
                differences[name+'_minus_'+baseline] = {}
                for model in ('content','hybrid'):
                    differences[name+'_minus_'+baseline][model] = {}
                    for metric, fn, k in [('ndcg10',ndcg_at_k,10), ('recall100',recall_at_k,100)]:
                        def values(variant):
                            return [fn(r[model], r['targets'], k) for r in results[variant]]
                        differences[name+'_minus_'+baseline][model][metric] = paired(values(name), values(baseline))
            summary['paired_differences'] = differences
            output[split_name] = summary
            print(split_name, 'complete', flush=True)
    report = dict(catalog=len(ids), audio=audio_info, lyrics=int(masks['lyrics'].sum()),
                  both=int((masks['audio'] & masks['lyrics']).sum()), variants=variants,
                  protocol='Fixed models; audio standardized on train only. Lyrics weight 0.10 and audio 0.10 when enabled; text weights rescaled, missing features renormalized. Previously inspected test, exploratory.', results=output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
