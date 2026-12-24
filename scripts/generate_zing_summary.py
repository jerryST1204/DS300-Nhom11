"""Generate resumable BGE-M3 metadata embeddings for the Zing-only catalog."""
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.work' / 'zing_summary_bge_m3'
MODEL = 'bge-m3:latest'
BATCH = 32


def main():
    with (ROOT / 'data/processed/tracks.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['source'] != 'zing' for r in rows):
        raise ValueError('Expected Zing-only catalog')
    ids = [r['track_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate track IDs')
    texts = ['. '.join(f'{label}: {r[key].strip()}' for label, key in
             [('Bài hát', 'title'), ('Nghệ sĩ', 'artist'), ('Thể loại', 'genre'), ('Năm', 'release_year')]
             if r[key].strip()) for r in rows]
    fingerprint = hashlib.sha256(json.dumps([MODEL, ids, texts], ensure_ascii=False).encode()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = OUT / 'input.json'
    info = dict(model=MODEL, fingerprint=fingerprint, count=len(ids), dimension=1024)
    if meta.exists():
        if json.loads(meta.read_text(encoding='utf8')) != info:
            raise ValueError('Input changed. Use a fresh output directory.')
    else:
        meta.write_text(json.dumps(info, indent=2), encoding='utf8')
        (OUT / 'track_ids.json').write_text(json.dumps(ids), encoding='utf8')
    for start in range(0, len(ids), BATCH):
        path = OUT / f'batch_{start:05d}.npy'
        batch = texts[start:start+BATCH]
        if path.exists():
            values = np.load(path)
        else:
            req = Request('http://127.0.0.1:11434/api/embed', json.dumps(dict(
                model=MODEL, input=batch, options=dict(num_gpu=0))).encode(),
                {'Content-Type': 'application/json'})
            with urlopen(req, timeout=300) as response:
                values = np.asarray(json.load(response)['embeddings'], dtype=np.float32)
        if values.shape != (len(batch), 1024) or not np.isfinite(values).all():
            raise ValueError(f'Invalid batch at {start}')
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError(f'Zero vector at {start}')
        if not path.exists():
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.save(f, values / norms)
            temp.replace(path)
        if start % (BATCH * 25) == 0 or start + BATCH >= len(ids):
            print(f'{min(start+BATCH, len(ids))}/{len(ids)}', flush=True)
    target = OUT / 'summary.npy'
    merged = np.lib.format.open_memmap(target.with_suffix('.tmp.npy'), mode='w+', dtype='float32', shape=(len(ids), 1024))
    for start in range(0, len(ids), BATCH):
        a = np.load(OUT / f'batch_{start:05d}.npy')
        merged[start:start+len(a)] = a
    merged.flush()
    del merged
    target.with_suffix('.tmp.npy').replace(target)
    print(f'Complete: {target}', flush=True)


if __name__ == '__main__':
    main()
