"""Validate the active Zing-only catalog and its aligned model inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
from load_data import load_catalog, load_split, song_index

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf8'))
    assert manifest['version'] == 7 and manifest['source'] == 'zing'
    for path, expected in manifest['sha256'].items():
        with (ROOT / path).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, path
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    assert len(ids) == len(set(ids)) == manifest['catalog']
    assert all(r['source'] == 'zing' and not r['huan_id'] for r in tracks)
    assert all(len(v) == len(ids) for v in vectors.values())
    assert all(len(v) == len(ids) for v in masks.values())
    assert not any(t.startswith('huan:') for t in song_index(tracks))
    matrices, mapping, queries = load_split()
    for split, matrix in matrices.items():
        assert matrix.shape == (len(mapping[split]), len(ids))
    lookup = set(ids)
    assert all(set(q['seed_ids'] + q['target_ids']) <= lookup and
               not set(q['seed_ids']) & set(q['target_ids']) for q in queries)
    config = json.loads((ROOT / 'reports/zing_only/config.json').read_text(encoding='utf8'))
    assert config['manifest_sha256'] == hashlib.sha256((ROOT / 'data/manifest.json').read_bytes()).hexdigest()
    with np.load(ROOT / 'reports/zing_only/two_tower.npz') as tower:
        assert np.array_equal(tower['track_ids'], ids)
    with np.load(ROOT / 'reports/zing_only/als.npz') as als:
        assert np.array_equal(als['ids'], ids)
    print(f'PASS: {len(ids)} Zing tracks, {len(queries)} evaluation queries; manifests and checkpoints aligned')


if __name__ == '__main__':
    main()
