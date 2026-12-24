"""Collect up to 1,000 additional public Zing lyrics embeddings, resumably.

Only embeddings and collection status are persisted. Stops on access denial.
"""
import csv
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser

import numpy as np
import requests
from bs4 import BeautifulSoup
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.work/lyrics_expansion_1000'
TARGET = 1000


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'data/processed/tracks.csv').open(encoding='utf8', newline='') as f:
        tracks = list(csv.DictReader(f))
    existing = set(json.loads((ROOT / 'data/embeddings/lyrics_track_ids.json').read_text(encoding='utf8')))
    support = load_npz(ROOT / 'data/splits/full/train.npz').getnnz(0)
    candidates = sorted((r for r in tracks if r['track_id'] not in existing and r['source'] == 'zing'
                         and r['page_url'] and support[int(r['song_id'])] > 0),
                        key=lambda r: (-int(support[int(r['song_id'])]),
                                       hashlib.sha256(r['track_id'].encode()).hexdigest()))
    db = sqlite3.connect(WORK / 'progress.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, status TEXT, words INTEGER, vector BLOB)')
    db.commit()
    session = requests.Session()
    rules = {}
    pending = []

    def flush():
        if not pending:
            return
        response = session.post('http://127.0.0.1:11434/api/embed', json=dict(
            model='bge-m3:latest', input=[text for _, _, text in pending], options=dict(num_gpu=0)), timeout=300)
        response.raise_for_status()
        a = np.asarray(response.json()['embeddings'], dtype=np.float32)
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        if a.shape != (len(pending), 1024) or not np.isfinite(a).all() or np.any(norms <= 0):
            raise ValueError('Invalid embedding response')
        for (code, words, _), vector in zip(pending, a / norms):
            db.execute('INSERT INTO results VALUES (?, ?, ?, ?)', (code, 'success', words, vector.tobytes()))
        db.commit()
        pending.clear()

    success = db.execute("SELECT count(*) FROM results WHERE status='success'").fetchone()[0]
    for row in candidates:
        if success + len(pending) >= TARGET:
            flush()
            break
        code = row['track_id']
        if db.execute('SELECT 1 FROM results WHERE id=?', (code,)).fetchone():
            continue
        url = row['page_url'].replace('https://zingmp3.vn/', 'https://m.zingmp3.vn/', 1)
        host = requests.utils.urlparse(url).netloc
        if host not in ('zingmp3.vn', 'm.zingmp3.vn'):
            continue
        if host not in rules:
            response = session.get(f'https://{host}/robots.txt', timeout=25)
            response.raise_for_status()
            rules[host] = RobotFileParser()
            rules[host].parse(response.text.splitlines())
        if not rules[host].can_fetch('*', url):
            raise PermissionError(f'robots.txt disallows {host}')
        time.sleep(0.6)
        response = session.get(url, timeout=25, allow_redirects=False)
        if response.status_code in (403, 429):
            flush()
            raise RuntimeError(f'Source returned {response.status_code}; collection stopped')
        if response.is_redirect or response.status_code != 200:
            db.execute('INSERT INTO results VALUES (?, ?, ?, ?)', (code, 'http_' + str(response.status_code), 0, None))
            db.commit()
            continue
        node = BeautifulSoup(response.content, 'html.parser').select_one('.lyrics-wrapper .lyrics-text')
        text = node.get_text(' ', strip=True) if node else ''
        words = len(re.findall(r'[^\W\d_]+', text))
        if words < 40 or len(set(text.casefold().split())) < 15:
            db.execute('INSERT INTO results VALUES (?, ?, ?, ?)', (code, 'no_valid_lyrics', words, None))
            db.commit()
            continue
        pending.append((code, words, text[:6000]))
        if len(pending) >= 8:
            flush()
            success = db.execute("SELECT count(*) FROM results WHERE status='success'").fetchone()[0]
            print(f'Lyrics embeddings {success}/{TARGET}', flush=True)
    flush()
    print('Final:', db.execute('SELECT status, count(*) FROM results GROUP BY status').fetchall(), flush=True)


if __name__ == '__main__':
    main()
