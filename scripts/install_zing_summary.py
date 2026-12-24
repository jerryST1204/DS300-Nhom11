"""Install completed metadata embeddings after validation; preserve previous inputs."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
WORK = ROOT / '.work' / 'zing_summary_bge_m3'
BACKUP = ROOT / '.work' / 'pre_summary_install'


def main():
    ids = json.loads((WORK / 'track_ids.json').read_text(encoding='utf8'))
    expected = json.loads((DATA / 'processed/track_ids.json').read_text(encoding='utf8'))
    a = np.load(WORK / 'summary.npy', mmap_mode='r')
    if ids != expected or a.shape != (len(ids), 1024) or not np.isfinite(a).all():
        raise ValueError('Invalid summary or catalog alignment')
    if not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid vector norms')
    if BACKUP.exists():
        raise FileExistsError(BACKUP)
    BACKUP.mkdir(parents=True)
    emb = DATA / 'embeddings'
    for path in [*emb.glob('summary.*.npy'), emb / 'masks.npz', DATA / 'manifest.json']:
        shutil.copy2(path, BACKUP / path.name)
    with np.load(emb / 'masks.npz') as masks:
        updated = dict(masks)
    updated['summary'] = np.ones(len(ids), dtype=bool)
    for start in range(0, len(ids), 15000):
        np.save(emb / f'summary.{start // 15000:03d}.npy', a[start:start+15000])
    np.savez(emb / 'masks.npz', **updated)
    manifest_path = DATA / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    for name in ['masks.npz', *[p.name for p in emb.glob('summary.*.npy')]]:
        path = emb / name
        with path.open('rb') as f:
            manifest['sha256'][path.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
    manifest['summary_method'] = 'BGE-M3 metadata: title, artist, genre, release year; L2 normalized'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(f'Installed {len(ids)} summary vectors. Previous files: {BACKUP}')


if __name__ == '__main__':
    main()
