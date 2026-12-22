"""Collect assigned public Zing lyrics embeddings. Resume using results.sqlite."""
import argparse
import csv
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import numpy as np
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
HOST = 'https://m.zingmp3.vn'
API = 'http://127.0.0.1:11434/api/'
MODEL = 'bge-m3:latest'
AGENT = 'DS300LyricsResearch'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=8)
    args = parser.parse_args()
    if not 0 < args.hours <= 24:
        parser.error('hours must be in (0, 24]')
    config = json.loads((ROOT / 'worker.json').read_text(encoding='utf-8'))
    with (ROOT / 'queue.csv').open(encoding='utf-8', newline='') as f:
        queue = list(csv.DictReader(f))
    if len({r['id'] for r in queue}) != len(queue):
        raise ValueError('Duplicate IDs')
    with requests.Session() as session, closing(sqlite3.connect(ROOT / 'results.sqlite')) as db:
        session.headers['User-Agent'] = AGENT
        db.execute('CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY,status TEXT,words INTEGER,vector BLOB,support INTEGER,seconds REAL)')
        db.execute('CREATE TABLE IF NOT EXISTS job_meta(worker TEXT, plan_sha256 TEXT)')
        meta = (config['worker'], config['plan_sha256'])
        existing = db.execute('SELECT * FROM job_meta').fetchall()
        if existing and existing != [meta]:
            raise ValueError('Result belongs to another assignment')
        if not existing:
            db.execute('INSERT INTO job_meta VALUES(?,?)', meta)
            db.commit()
        seen = {r[0] for r in db.execute('SELECT id FROM results')}
        if not seen <= {r['id'] for r in queue}:
            raise ValueError('Unknown IDs in checkpoint')
        tags = session.get(API + 'tags', timeout=15).json()['models']
        if not any(m['name'] == MODEL and m['digest'] == config['model_digest'] for m in tags):
            raise ValueError('Install the matching bge-m3:latest model first')
        robots = session.get(HOST + '/robots.txt', timeout=25, allow_redirects=False)
        if robots.status_code != 200 or 'user-agent:' not in robots.text.lower():
            raise PermissionError('Cannot verify robots.txt')
        rules = RobotFileParser()
        rules.parse(robots.content.decode('utf-8-sig').splitlines())
        rate = rules.request_rate(AGENT)
        delay = max(1, rules.crawl_delay(AGENT) or 0, rate.seconds / rate.requests if rate else 0)
        start = time.monotonic()
        last_request = 0
        for item in queue:
            code, url = item['id'], item['url']
            if code in seen:
                continue
            if time.monotonic() - start >= args.hours * 3600:
                break
            parsed = urlsplit(url)
            if (parsed.scheme != 'https' or parsed.netloc not in ('zingmp3.vn', 'm.zingmp3.vn')
                    or not parsed.path.startswith('/bai-hat/') or not parsed.path.endswith('/' + code + '.html')):
                raise ValueError('Invalid Zing URL')
            if not rules.can_fetch(AGENT, url):
                raise PermissionError('URL disallowed by robots.txt')
            time.sleep(max(0, delay - (time.monotonic() - last_request)))
            then = time.monotonic()
            page = session.get(url, timeout=25, allow_redirects=False)
            last_request = time.monotonic()
            if page.status_code in (401, 403, 429) or page.headers.get('Retry-After'):
                raise PermissionError(f'Source requested stop: HTTP {page.status_code}')
            if page.status_code >= 500:
                raise RuntimeError(f'Temporary source failure: HTTP {page.status_code}; resume later')
            blob, words = None, 0
            if page.status_code != 200:
                status = 'http_' + str(page.status_code)
            else:
                node = BeautifulSoup(page.content, 'html.parser').select_one('.lyrics-wrapper .lyrics-text')
                text = node.get_text(' ', strip=True) if node else ''
                tokens = re.findall(r'[^\W\d_]+', text.casefold())
                words = len(tokens)
                if words < 40 or len(set(tokens)) < 15:
                    status = 'no_valid_lyrics'
                else:
                    response = session.post(API + 'embed', timeout=180, json={
                        'model': MODEL, 'input': [text[:6000]], 'options': {'num_gpu': 0}})
                    response.raise_for_status()
                    vector = np.asarray(response.json()['embeddings'], dtype=np.float32)
                    if (vector.shape != (1, 1024) or not np.isfinite(vector).all()
                            or not np.allclose(np.linalg.norm(vector, axis=1), 1, atol=1e-4)):
                        raise ValueError('Invalid embedding')
                    status, blob = 'success', vector[0].tobytes()
            with db:
                db.execute('INSERT INTO results VALUES(?,?,?,?,?,?)',
                           (code, status, words, blob, int(item['support']), time.monotonic() - then))
            seen.add(code)
            if len(seen) % 10 == 0:
                print(f'Checked {len(seen)}/{len(queue)}', flush=True)
        print('Status:', db.execute('SELECT status, count(*) FROM results GROUP BY status').fetchall())


if __name__ == '__main__':
    main()
