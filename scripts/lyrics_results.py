"""Export or merge assigned lyric vectors and statuses without sharing raw lyrics."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from scripts import lyrics_overnight as collector
from scripts.lyrics_jobs import OWNERS, PLAN, full_queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('export', 'merge'))
    parser.add_argument('worker', choices=OWNERS)
    parser.add_argument('file', type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    allowed = set(plan['assignments'][args.worker])
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    local = collector.WORK / 'progress.sqlite'
    if args.action == 'export':
        if args.file.exists():
            raise FileExistsError(args.file)
        with closing(sqlite3.connect(local.as_uri() + '?mode=ro', uri=True)) as src:
            collector.audit(src, allowed | {r[0] for r in src.execute('SELECT id FROM results')})
            rows = [row for row in src.execute('SELECT * FROM results') if row[0] in allowed]
        with closing(sqlite3.connect(args.file)) as dst, dst:
            dst.execute('CREATE TABLE results(id TEXT PRIMARY KEY,status TEXT,words INTEGER,vector BLOB,support INTEGER,seconds REAL)')
            dst.executemany('INSERT INTO results VALUES(?,?,?,?,?,?)', rows)
            dst.execute('CREATE TABLE job_meta(worker TEXT, plan_sha256 TEXT)')
            dst.execute('INSERT INTO job_meta VALUES(?,?)', (args.worker, plan_hash))
        print('Exported', len(rows), 'rows to', args.file)
    else:
        rows, _ = full_queue()
        if not allowed <= {r[0] for r in rows} or not local.exists():
            raise ValueError('Original local checkpoint and matching catalog required')
        with closing(sqlite3.connect(args.file.resolve().as_uri() + '?mode=ro', uri=True)) as src:
            if src.execute('SELECT * FROM job_meta').fetchall() != [(args.worker, plan_hash)]:
                raise ValueError('Worker or plan mismatch')
            collector.audit(src, allowed)
            incoming = src.execute('SELECT * FROM results').fetchall()
        with closing(sqlite3.connect(local)) as dst, dst:
            dst.execute('BEGIN IMMEDIATE')
            for row in incoming:
                previous = dst.execute('SELECT * FROM results WHERE id=?', (row[0],)).fetchone()
                if previous is not None and previous != row:
                    raise ValueError('Conflicting result: ' + row[0])
                if previous is None:
                    dst.execute('INSERT INTO results VALUES(?,?,?,?,?,?)', row)
        print('Merged', len(incoming), 'rows')


if __name__ == '__main__':
    main()
