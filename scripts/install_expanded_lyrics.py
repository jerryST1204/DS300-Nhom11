"""Install the completed 1,000-song expansion with aligned IDs and hashes."""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
WORK = ROOT / '.work/lyrics_expansion_1000'
BACKUP = ROOT / '.work/pre_lyrics_install'


def main():
    emb = DATA / 'embeddings'
    ids = json.loads((emb / 'lyrics_track_ids.json').read_text(encoding='utf8'))
    catalog = set(json.loads((DATA / 'processed/track_ids.json').read_text(encoding='utf8')))
    with sqlite3.connect(f'file:{WORK / "progress.sqlite"}?mode=ro', uri=True) as db:
        rows = db.execute("SELECT id, vector FROM results WHERE status='success' ORDER BY id").fetchall()
    if len(rows) != 1000 or any(t in ids or t not in catalog for t, _ in rows):
        raise ValueError('Expected 1,000 new catalog IDs')
    new = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in rows])
    if new.shape != (1000, 1024) or not np.isfinite(new).all() or not np.allclose(np.linalg.norm(new, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid vectors')
    combined = np.concatenate([np.load(emb / 'lyrics.npy'), new])
    if BACKUP.exists():
        raise FileExistsError(BACKUP)
    BACKUP.mkdir(parents=True)
    for p in [emb / 'lyrics.npy', emb / 'lyrics_track_ids.json', DATA / 'manifest.json']:
        shutil.copy2(p, BACKUP / p.name)
    np.save(emb / 'lyrics.npy', combined)
    (emb / 'lyrics_track_ids.json').write_text(json.dumps(ids + [t for t, _ in rows]), encoding='utf8')
    path = DATA / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf8'))
    for name in ('lyrics.npy', 'lyrics_track_ids.json'):
        p = emb / name
        with p.open('rb') as f:
            manifest['sha256'][p.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
    manifest['lyrics_expansion'] = 'BGE-M3, 1000 public Zing lyrics; train-support priority'
    path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(f'Installed {len(combined)} lyric vectors', flush=True)


if __name__ == '__main__':
    main()
