"""Phase 7. Staged collection, local BGE-M3 only. No changes to data/."""
import argparse
from contextlib import closing, contextmanager
import csv
import hashlib
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser
from urllib.parse import urlsplit

import numpy as np
import requests
from bs4 import BeautifulSoup
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
WORK = ROOT/'.work/lyrics_overnight'
HOST = 'https://m.zingmp3.vn'
API = 'http://127.0.0.1:11434/api/'
MODEL = 'bge-m3:latest'
AGENT = 'DS300LyricsResearch'
LOG = logging.getLogger('lyrics')


def queue():
    with (DATA/'processed/tracks.csv').open(encoding='utf-8-sig',newline='') as f:
        tracks = list(csv.DictReader(f))
    ids = json.loads((DATA/'processed/track_ids.json').read_text())
    old = json.loads((DATA/'embeddings/lyrics_track_ids.json').read_text())
    existing = set(old)
    support = load_npz(DATA/'splits/full/train.npz').getnnz(0)
    if ([r['track_id'] for r in tracks]!=ids or len(ids)!=len(set(ids)) or len(ids)!=len(support)
            or not existing<=set(ids) or len(existing)!=len(old)):
        raise ValueError('Catalog ID alignment')
    validate(np.load(DATA/'embeddings/lyrics.npy',mmap_mode='r'),len(old))
    prior = ROOT/'.work/lyrics_expansion_1000/progress.sqlite'
    misses=set()
    if prior.exists():
        db=sqlite3.connect(prior.as_uri()+'?mode=ro',uri=True)
        misses={r[0] for r in db.execute("SELECT id FROM results WHERE status='no_valid_lyrics'")}
        db.close()
    rows=[]
    for i,r in enumerate(tracks):
        t=r['track_id']
        u=urlsplit(r['page_url'])
        if (t in existing or r['source']!='zing' or r['url_basis']!='zing' or not support[i]
            or u.scheme!='https' or u.netloc not in ('zingmp3.vn','m.zingmp3.vn')
            or not u.path.startswith('/bai-hat/') or not u.path.endswith('/'+t+'.html')):
            continue
        rows.append((t,HOST+u.path,int(support[i])))
    rows.sort(key=lambda r:(r[0] in misses,-r[2],r[0]))
    return rows,existing


def validate(a,n):
    if a.shape!=(n,1024) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4):
        raise ValueError('Invalid vector')


def request(session,method,url,delay=0,**kwargs):
    for attempt in range(3):
        time.sleep(max(delay,2**attempt if attempt else 0))
        try:
            r=session.request(method,url,allow_redirects=False,**kwargs)
            if r.status_code in (401,403,429):
                raise PermissionError(f'Access denied {r.status_code}, stopping')
            if r.status_code not in (408,500,502,503,504):
                return r
            if r.headers.get('Retry-After'):
                raise RuntimeError('Server requested backoff. Stop and resume later.')
            r.raise_for_status()
        except (requests.Timeout,requests.ConnectionError,requests.HTTPError):
            if attempt==2:
                raise
            LOG.warning('Temporary error, retry %d/2',attempt+1)


def rules(session):
    r=request(session,'GET',HOST+'/robots.txt',timeout=25)
    if r.status_code!=200 or 'user-agent:' not in r.text.lower():
        raise PermissionError('Cannot verify robots.txt')
    robot=RobotFileParser()
    robot.parse(r.content.decode('utf-8-sig').splitlines())
    rate=robot.request_rate(AGENT)
    return robot,max(1,robot.crawl_delay(AGENT) or 0,rate.seconds/rate.requests if rate else 0)


def collect(session,url,delay):
    page=request(session,'GET',url,delay,timeout=25)
    if page.status_code!=200:
        return 'http_'+str(page.status_code),0,None
    node=BeautifulSoup(page.content,'html.parser').select_one('.lyrics-wrapper .lyrics-text')
    text=node.get_text(' ',strip=True) if node else ''
    tokens=re.findall(r'[^\W\d_]+',text.casefold())
    if len(tokens)<40 or len(set(tokens))<15:
        return 'no_valid_lyrics',len(tokens),None
    resp=request(session,'POST',API+'embed',timeout=180,json=dict(
        model=MODEL,input=[text[:6000]],options=dict(num_gpu=0)))
    resp.raise_for_status()
    a=np.asarray(resp.json()['embeddings'],dtype=np.float32)
    validate(a,1)
    return 'success',len(tokens),a[0].tobytes()


def audit(db,allowed):
    seen=set()
    success=0
    for t,status,blob in db.execute('SELECT id,status,vector FROM results'):
        if t not in allowed or t in seen or (status=='success')!=(blob is not None):
            raise ValueError('Checkpoint inconsistent: '+t)
        seen.add(t)
        if blob is not None:
            validate(np.frombuffer(blob,dtype=np.float32)[None,:],1)
            success+=1
    return seen,success


@contextmanager
def awake(enabled):
    """Keep Windows awake only for this thread while collecting, allowing display sleep."""
    import sys
    if not enabled or sys.platform != 'win32':
        yield
        return
    import ctypes
    set_state=ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes=[ctypes.c_uint]
    set_state.restype=ctypes.c_uint
    continuous=0x80000000
    previous=set_state(continuous | 1)
    if not previous:
        raise OSError('Cannot prevent idle sleep')
    try:
        yield
    finally:
        if not set_state(previous):
            LOG.warning('Could not restore execution state before exit')


def run(args):
    with closing(sqlite3.connect(WORK/'progress.sqlite')) as db, requests.Session() as session:
        execute(args,db,session)


def execute(args,db,session):
    rows,old=queue()
    allowed={t for t,_,_ in rows}
    db.execute('CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY,status TEXT,words INTEGER,vector BLOB,support INTEGER,seconds REAL)')
    db.execute('CREATE TABLE IF NOT EXISTS provenance(signature TEXT PRIMARY KEY)')
    seen,success=audit(db,allowed)
    LOG.info('existing=%d eligible=%d checked=%d staged=%d',len(old),len(rows),len(seen),success)
    if args.audit or len(seen)>=args.limit or len(old)+success>=args.total:
        return
    session.headers['User-Agent']=AGENT
    tags=request(session,'GET',API+'tags',timeout=10).json()['models']
    digest=next(m['digest'] for m in tags if m['name']==MODEL)
    expected=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['song_text']['digest']
    if digest!=expected:
        raise ValueError('Local BGE-M3 revision differs from catalog')
    LOG.info('model=%s digest=%s target=%d hours=%s limit=%d',MODEL,digest,args.total,args.hours,args.limit)
    sig=hashlib.sha256(json.dumps([rows,sorted(old),digest]).encode()).hexdigest()
    if db.execute('SELECT signature FROM provenance').fetchall() not in ([],[(sig,)]):
        raise ValueError('Catalog, queue or model changed')
    with db:
        db.execute('INSERT OR IGNORE INTO provenance VALUES (?)',(sig,))
    robot,delay=rules(session)
    start=time.monotonic()
    refresh=start+3600
    first=success
    for t,url,support in rows:
        if len(seen)>=args.limit or len(old)+success>=args.total or time.monotonic()-start>=args.hours*3600:
            break
        if t in seen or (getattr(args, 'selected_ids', None) is not None and t not in args.selected_ids):
            continue
        if time.monotonic()>=refresh:
            robot,delay=rules(session)
            refresh=time.monotonic()+3600
        if not robot.can_fetch(AGENT,url):
            raise PermissionError('Disallowed by robots.txt')
        then=time.monotonic()
        status,count,blob=collect(session,url,delay)
        with db:
            db.execute('INSERT INTO results VALUES(?,?,?,?,?,?)',(t,status,count,blob,support,time.monotonic()-then))
        seen.add(t)
        success+=int(blob is not None)
        if status.startswith('http_3'):
            LOG.warning('Skipped %s: %s (redirect not followed)',t,status)
        if len(seen)%10==0:
            rate=(success-first)*3600/(time.monotonic()-start)
            eta=(args.total-len(old)-success)/rate if rate else None
            LOG.info('checked=%d staged=%d rate=%.1f/h ETA=%s h',len(seen),success,rate,round(eta,2) if eta else '-')
    if audit(db,allowed)!=(seen,success):
        raise ValueError('Final validation failed')
    LOG.info('verified %s elapsed=%.1fs',db.execute('SELECT status,count(*) FROM results GROUP BY status').fetchall(),time.monotonic()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=100,help='Cumulative checked tracks including previous runs')
    parser.add_argument('--total',type=int,default=12000,help='Existing + staged vectors')
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--audit',action='store_true')
    WORK.mkdir(exist_ok=True,parents=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(WORK/'run.log',encoding='utf8')])
    args=parser.parse_args()
    if args.limit<1 or args.total<1 or not 0<args.hours<=24:
        parser.error('Require positive limits and a duration of at most 24 hours')
    try:
        # Process lock is automatically released by SQLite on exit or interruption.
        with closing(sqlite3.connect(WORK/'collector.lock.sqlite',timeout=0)) as lock:
            if not args.audit:
                lock.execute('BEGIN EXCLUSIVE')
            with awake(not args.audit):
                run(args)
    except KeyboardInterrupt:
        LOG.info('Interrupted. Committed rows preserved.')
        raise
    except Exception:
        LOG.exception('Stopped. Check the source and log before restarting.')
        raise
