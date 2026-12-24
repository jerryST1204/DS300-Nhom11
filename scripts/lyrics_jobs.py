"""Create a fixed three-worker plan and resume one worker's Zing lyric collection."""
import argparse
import csv
import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from scripts import lyrics_overnight as collector
from scripts.collect_all import signature

PLAN = collector.ROOT / 'lyric_jobs' / 'assignments.json'
WORKER = PLAN.with_name('worker.json')
OWNERS = ('local', 'huan', 'phu')


def full_queue():
    rows, old = collector.queue()
    known = {row[0] for row in rows}
    extra = []
    with (collector.DATA / 'processed/tracks.csv').open(encoding='utf-8-sig', newline='') as stream:
        for track in csv.DictReader(stream):
            code = track['track_id']
            url = urlsplit(track['page_url'])
            if (code in known or code in old or track['source'] != 'zing'
                    or track['url_basis'] != 'zing' or url.scheme != 'https'
                    or url.netloc not in ('zingmp3.vn', 'm.zingmp3.vn')
                    or not url.path.startswith('/bai-hat/') or not url.path.endswith('/' + code + '.html')):
                continue
            known.add(code)
            extra.append((code, collector.HOST + url.path, 0))
    rows.extend(sorted(extra, key=lambda row: row[0]))
    return rows, old


def queue_hash(rows, old):
    # Local historical retry priorities may differ when .work is absent on another PC.
    return hashlib.sha256(json.dumps([sorted(rows), sorted(old)], ensure_ascii=True).encode()).hexdigest()


def read_checked(rows):
    path = collector.WORK / 'progress.sqlite'
    if not path.exists():
        return set()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        checked, _ = collector.audit(db, {r[0] for r in rows})
        return checked


def create_plan():
    rows, old = full_queue()
    checked = read_checked(rows)
    remaining = [row[0] for row in rows if row[0] not in checked]
    assignments = {owner: remaining[i::len(OWNERS)] for i, owner in enumerate(OWNERS)}
    plan = dict(version=1, queue_sha256=queue_hash(rows, old), checked_at_split=len(checked),
                existing_vectors=len(old), assignments=assignments)
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with PLAN.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print_counts(plan)


def print_counts(plan):
    print('Existing vectors:', plan['existing_vectors'], '| previously checked:', plan['checked_at_split'])
    for owner in OWNERS:
        print(owner, len(plan['assignments'][owner]))


def run_worker(owner, hours):
    rows, old = full_queue()
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if plan['queue_sha256'] != queue_hash(rows, old):
        raise ValueError('Catalog or queue changed; do not regenerate the shared plan independently')
    assigned = plan['assignments']
    flat = [code for group in assigned.values() for code in group]
    if len(flat) != len(set(flat)) or not set(flat) <= {row[0] for row in rows}:
        raise ValueError('Invalid assignment IDs')
    if not 0 < hours <= 24:
        raise ValueError('Hours must be in (0, 24]')
    collector.WORK.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(collector.WORK / 'run.log', encoding='utf-8')])
    args = argparse.Namespace(limit=len(rows), total=len(old) + len(rows), hours=hours,
                              audit=False, selected_ids=set(assigned[owner]))
    print(f'Worker {owner}: {len(args.selected_ids)} assigned IDs', flush=True)
    with closing(sqlite3.connect(collector.WORK / 'collector.lock.sqlite', timeout=0)) as lock:
        lock.execute('BEGIN EXCLUSIVE')
        # The original local checkpoint was created with the shorter train-priority queue.
        path = collector.WORK / 'progress.sqlite'
        if path.exists():
            original, original_old = collector.queue()
            digest = json.loads((collector.DATA / 'manifest.json').read_text(encoding='utf-8'))['song_text']['digest']
            with closing(sqlite3.connect(path)) as db:
                collector.audit(db, {r[0] for r in rows})
                stored = db.execute('SELECT signature FROM provenance').fetchall()
                before, after = signature(original, original_old, digest), signature(rows, old, digest)
                if stored == [(before,)]:
                    with db:
                        db.execute('UPDATE provenance SET signature=?', (after,))
                elif stored != [(after,)]:
                    raise ValueError('Checkpoint provenance mismatch')
        collector.queue = lambda: (rows, old)
        with collector.awake(True):
            collector.run(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--create-plan', action='store_true', help='Create once from the original local checkpoint')
    parser.add_argument('--worker', choices=OWNERS)
    parser.add_argument('--hours', type=float, default=8)
    parser.add_argument('--counts', action='store_true')
    args = parser.parse_args()
    if args.create_plan:
        create_plan()
    elif args.counts:
        print_counts(json.loads(PLAN.read_text(encoding='utf-8')))
    else:
        owner = args.worker or (json.loads(WORKER.read_text(encoding='utf-8'))['worker'] if WORKER.exists() else 'local')
        if owner not in OWNERS:
            parser.error('Invalid worker')
        run_worker(owner, args.hours)


if __name__ == '__main__':
    main()
