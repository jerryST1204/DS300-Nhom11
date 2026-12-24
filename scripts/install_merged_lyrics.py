"""Merge validated local and Phú checkpoints into the Zing-only Lyrics catalog."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
LOCAL = ROOT / '.work/lyrics_overnight/progress.sqlite'
PLAN = ROOT / 'lyric_jobs/assignments.json'
CONFIG = ROOT / 'reports/zing_only/config.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def read_db(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError(f'Invalid SQLite: {path.name}')
        rows = db.execute('SELECT id,status,words,vector,support,seconds FROM results').fetchall()
        meta = db.execute("SELECT name FROM sqlite_master WHERE name='job_meta'").fetchone()
        job = db.execute('SELECT worker,plan_sha256 FROM job_meta').fetchall() if meta else []
    return {r[0]: r for r in rows}, job


def valid_vector(blob):
    if blob is None or len(blob) != 1024 * 4:
        return False
    v = np.frombuffer(blob, dtype=np.float32)
    return bool(np.isfinite(v).all() and np.isclose(np.linalg.norm(v), 1, atol=1e-4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phu', type=Path, required=True, help='Path to Phú results.sqlite checkpoint')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    manifest_path = DATA / 'manifest.json'
    manifest = read_json(manifest_path)
    config = read_json(CONFIG)
    if config['manifest_sha256'] != digest(manifest_path):
        raise ValueError('Configuration does not match current manifest')
    emb = DATA / 'embeddings'
    files = [emb / 'lyrics.npy', emb / 'lyrics_track_ids.json', manifest_path, CONFIG]
    for path in files[:2]:
        if digest(path) != manifest['sha256'][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f'Manifest mismatch: {path.name}')
    ids = read_json(files[1])
    set_ids = set(ids)
    catalog = set(read_json(DATA / 'processed/track_ids.json'))
    old = np.load(files[0], allow_pickle=False)
    if (len(ids) != len(set(ids)) or not set(ids) <= catalog or old.shape != (len(ids), 1024)
            or not np.isfinite(old).all() or not np.allclose(np.linalg.norm(old, axis=1), 1, atol=1e-4)):
        raise ValueError('Invalid existing Lyrics')
    plan = read_json(PLAN)
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    local, _ = read_db(LOCAL)
    phu, job = read_db(args.phu)
    if job != [('phu', plan_hash)] or not phu.keys() <= set(plan['assignments']['phu']):
        raise ValueError('Phú checkpoint does not match assignment')
    merged = dict(local)
    for t, row in phu.items():
        if t in merged:
            # Separate runs may produce slightly different floats. Keep the local copy.
            if merged[t][1:3] != row[1:3]:
                raise ValueError(f'Conflicting status/word count: {t}')
        else:
            merged[t] = row
    for t, row in merged.items():
        if t not in catalog or (row[1] == 'success' and not valid_vector(row[3])) or (row[1] != 'success' and row[3] is not None):
            raise ValueError(f'Invalid result: {t}')
    additions = sorted(t for t, row in merged.items() if row[1] == 'success' and t not in set_ids)
    print(f'Existing {len(ids)}, additional {len(additions)}, total {len(ids)+len(additions)}', flush=True)
    if not args.apply:
        return
    work = ROOT / '.work/lyrics_merge' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup, stage = work / 'backup', work / 'stage'
    backup.mkdir(parents=True)
    stage.mkdir()
    for path in files:
        shutil.copy2(path, backup / path.name)
    # Store all statuses and vectors separately for audit and future merges.
    with closing(sqlite3.connect(stage / 'merged.sqlite')) as db, db:
        db.execute('CREATE TABLE results(id TEXT PRIMARY KEY,status TEXT,words INTEGER,vector BLOB,support INTEGER,seconds REAL)')
        db.executemany('INSERT INTO results VALUES(?,?,?,?,?,?)', merged.values())
        db.execute('CREATE TABLE merge_meta(key TEXT PRIMARY KEY,value TEXT)')
        db.executemany('INSERT INTO merge_meta VALUES(?,?)',
                       [('plan_sha256', plan_hash), ('local_sha256', digest(LOCAL)), ('phu_sha256', digest(args.phu))])
    extra = np.stack([np.frombuffer(merged[t][3], dtype=np.float32) for t in additions]) if additions else np.empty((0,1024), np.float32)
    np.save(stage / 'lyrics.npy', np.concatenate([old, extra]))
    (stage / 'lyrics_track_ids.json').write_text(json.dumps(ids + additions), encoding='utf8')
    for name in ('lyrics.npy', 'lyrics_track_ids.json'):
        manifest['sha256']['data/embeddings/' + name] = digest(stage / name)
    manifest['lyrics_expansion'] = dict(model='bge-m3', digest=manifest['song_text']['digest'],
        previous=len(ids), added=len(additions), total=len(ids)+len(additions),
        sources=['local checkpoint', 'Phú checkpoint'], duplicate_policy='retain existing local vector')
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + '\n', encoding='utf8')
    config['lyrics_catalog_update'] = dict(previous_manifest_sha256=digest(manifest_path),
        total_vectors=len(ids)+len(additions), model_weights='unchanged',
        metrics='Existing reports predate this Lyrics expansion; reevaluation required')
    config['manifest_sha256'] = digest(stage / 'manifest.json')
    (stage / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    installed = []
    try:
        for path in files:
            os.replace(stage / path.name, path)
            installed.append(path)
    except OSError:
        for path in installed:
            shutil.copy2(backup / path.name, path)
        raise
    print(f'Installed. Backup and merged checkpoint: {work}', flush=True)


if __name__ == '__main__':
    main()
