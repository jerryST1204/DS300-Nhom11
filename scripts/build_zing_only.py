"""Build a Zing-only catalog from the existing snapshot without changing split membership."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz

from load_data import load_vectors

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / '.work' / 'v6_data_backup'
NEW = ROOT / '.work' / 'zing_stage'


def read_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def main():
    if NEW.exists():
        raise FileExistsError(f'Remove or inspect existing staging directory: {NEW}')
    for folder in ('processed', 'embeddings', 'splits'):
        (NEW / folder).mkdir(parents=True)
    fields, tracks = read_csv(OLD / 'processed/tracks.csv')
    keep = np.array([i for i, t in enumerate(tracks) if t['source'] == 'zing'])
    selected = [dict(tracks[i], song_id=str(j), huan_id='') for j, i in enumerate(keep)]
    ids = [t['track_id'] for t in selected]
    allowed = set(ids)
    index = {t: i for i, t in enumerate(ids)}
    write_csv(NEW / 'processed/tracks.csv', fields, selected)
    dump(NEW / 'processed/track_ids.json', ids)
    fields, rows = read_csv(OLD / 'processed/id_map.csv')
    write_csv(NEW / 'processed/id_map.csv', fields, [dict(r, song_id=str(index[r['track_id']]), huan_id='')
              for r in rows if r['track_id'] in allowed])
    for name, key in [('aliases.csv', 'canonical_id'), ('audio_ids.csv', 'track_id'),
                      ('language_review.csv', 'track_id')]:
        fields, rows = read_csv(OLD / 'processed' / name)
        write_csv(NEW / 'processed' / name, fields, [r for r in rows if r[key] in allowed])
    fields, rows = read_csv(OLD / 'processed/demo_tracks.csv')
    write_csv(NEW / 'processed/demo_tracks.csv', fields, [dict(r, song_id=str(index[r['track_id']]), huan_id='')
              for r in rows if r['track_id'] in allowed])
    demo = json.loads((OLD / 'processed/demo_90_10.json').read_text(encoding='utf8'))
    dump(NEW / 'processed/demo_90_10.json', [t for t in demo if t in allowed])
    with (OLD / 'processed/playlists.jsonl').open(encoding='utf8') as src, (NEW / 'processed/playlists.jsonl').open('w', encoding='utf8') as dst:
        for line in src:
            row = json.loads(line)
            filtered = [t for t in row['track_ids'] if t in allowed]
            if filtered != row['track_ids']:
                raise ValueError('Playlist changed: rebuild split queries before proceeding')
            dst.write(line)
    for name in ('emotion', 'summary'):
        values = np.asarray(load_vectors(OLD / 'embeddings', name))[keep]
        for n, start in enumerate(range(0, len(values), 15000)):
            np.save(NEW / 'embeddings' / f'{name}.{n:03}.npy', values[start:start + 15000])
    with np.load(OLD / 'embeddings/masks.npz') as masks:
        np.savez(NEW / 'embeddings/masks.npz', **{k: masks[k][keep] for k in masks.files})
    for name in ('audio.npy', 'audio_mask.npy'):
        np.save(NEW / 'embeddings' / name, np.load(OLD / 'embeddings' / name)[keep])
    lyric_ids = json.loads((OLD / 'embeddings/lyrics_track_ids.json').read_text(encoding='utf8'))
    positions = [i for i, t in enumerate(lyric_ids) if t in allowed]
    dump(NEW / 'embeddings/lyrics_track_ids.json', [lyric_ids[i] for i in positions])
    np.save(NEW / 'embeddings/lyrics.npy', np.load(OLD / 'embeddings/lyrics.npy', mmap_mode='r')[positions])
    for folder in (OLD / 'splits').rglob('*'):
        relative = folder.relative_to(OLD / 'splits')
        out = NEW / 'splits' / relative
        if folder.is_dir():
            out.mkdir(parents=True, exist_ok=True)
        elif folder.suffix == '.npz':
            save_npz(out, load_npz(folder)[:, keep].tocsr())
        elif folder.name == 'train_track_ids.json':
            dump(out, [t for t in json.loads(folder.read_text(encoding='utf8')) if t in allowed])
        else:
            shutil.copy2(folder, out)
    hashes = {}
    for path in sorted(NEW.rglob('*')):
        if path.is_file():
            with path.open('rb') as f:
                hashes['data/' + path.relative_to(NEW).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
    dump(NEW / 'manifest.json', dict(version=7, catalog=len(ids), source='zing', sha256=hashes))
    print(f'Staged {len(ids)} Zing tracks; excluded {len(tracks)-len(ids)} tracks at {NEW}', flush=True)


if __name__ == '__main__':
    main()
