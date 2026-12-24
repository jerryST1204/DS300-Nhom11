"""Retrain on Zing-only data with the previously selected, fixed V6 settings.

The old test has already been inspected. Results are a repeat evaluation on
the same playlist split, not a fresh independent test.
"""
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import load_catalog, load_split
from recommendation.evaluator import score_queries
from recommendation.final_eval import build_models
from recommendation.models.als import ImplicitALS
from recommendation.models.item_knn import ItemKNN
from recommendation.models.two_tower import TwoTower

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/zing_only'


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'test.json').exists():
        raise FileExistsError('Results already exist; inspect before rerunning')
    frozen = json.loads((ROOT / 'recommendation/results/test/frozen_config.json').read_text(encoding='utf8'))
    settings = frozen['settings']
    serving = json.loads((ROOT/'reports/lyrics_comparison/serving.json').read_text())
    weight = serving['lyrics_weight']
    settings['m3']['lyrics_weight'] = weight
    settings['m3']['ranking'] = 'Weighted mean over available features, renormalized per candidate'
    for key in ('ranking','diversity'):
        settings['m6'][key] = settings['m6'][key].replace('Emotion', 'Song Text Embedding')
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    assert all(t['source'] == 'zing' and not t['huan_id'] for t in tracks)
    full, mapping, queries = load_split()
    warm, _, _ = load_split('warm')
    assert full['train'].shape[1] == len(ids)
    train = full['train']
    print('Training Two-Tower', flush=True)
    tower_cfg = settings['m4']['settings']
    tower = TwoTower(ids, vectors['emotion'], masks['emotion'],
                     dimensions=tower_cfg['dimensions'], seed=tower_cfg['seed'])
    losses = []
    with threadpool_limits(limits=1, user_api='blas'):
        for epoch in range(settings['m4']['best_epoch']):
            loss, _ = tower.fit_epoch(train, **{k: tower_cfg[k] for k in ('batch_size', 'learning_rate', 'temperature')})
            losses.append(loss)
            print(f'Two-Tower epoch {epoch + 1}: {loss:.5f}', flush=True)
        checkpoint = OUT / 'two_tower.npz'
        np.savez(checkpoint, weights=tower.weights, epoch=settings['m4']['best_epoch'], track_ids=ids)
        settings['m4']['checkpoint'] = checkpoint.relative_to(ROOT).as_posix()
        print('Training Item-KNN and implicit ALS', flush=True)
        knn = ItemKNN(warm['train'], ids)
        als = ImplicitALS(warm['train'], ids, factors=settings['m2']['best_factors'], **settings['m2']['settings'])
        np.savez(OUT / 'als.npz', songs=als.songs, base=als.base, active=als.active, ids=ids)
        models, diversity = build_models(settings, train, ids, vectors, masks, collaborative=(knn, als), lyrics_weight=weight)
        manifest = ROOT / 'data/manifest.json'
        write(OUT / 'config.json', dict(dataset='Zing-only v7', settings=settings, losses=losses,
              manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
              selection='Fixed V6 training and validation-selected Lyrics weight; retrained on V7 train, no test tuning',
              test_status='Previously inspected playlist split; repeat evaluation'))
        for split in ('val', 'test'):
            subset = [q for q in queries if q['split'] == split]
            assert [q['playlist_id'] for q in subset] == mapping[split]
            results = {}
            for name, recommend in models.items():
                print(f'Evaluating {split}: {name}', flush=True)
                results[name] = score_queries(recommend, subset, ids,
                                             diversity=diversity if name in ('m5', 'm6') else None)
            assert results['m5']['recall@100'] == results['m6']['recall@100']
            write(OUT / f'{split}.json', dict(dataset='Zing-only v7', split=split, metrics=results))
    print('Finished', flush=True)


if __name__ == '__main__':
    main()
