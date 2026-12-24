import argparse,csv,hashlib,json,sqlite3
from contextlib import closing
from urllib.parse import urlsplit
import requests
from scripts import lyrics_overnight as p

def signature(rows,old,digest):
    return hashlib.sha256(json.dumps([rows,sorted(old),digest]).encode()).hexdigest()

def main():
    original=p.queue
    rows,old=original()
    known={r[0] for r in rows}
    with (p.DATA/'processed/tracks.csv').open(encoding='utf-8-sig',newline='') as f:
        tracks=list(csv.DictReader(f))
    extra=[]
    for r in tracks:
        t=r['track_id']; u=urlsplit(r['page_url'])
        if (t in known or t in old or r['source']!='zing' or r['url_basis']!='zing'
            or u.scheme!='https' or u.netloc not in ('zingmp3.vn','m.zingmp3.vn')
            or not u.path.startswith('/bai-hat/') or not u.path.endswith('/'+t+'.html')):
            continue
        extra.append((t,p.HOST+u.path,0))
    allrows=rows+sorted(extra,key=lambda x:x[0])
    assert len({r[0] for r in allrows})==len(allrows)
    digest=next(m['digest'] for m in requests.get(p.API+'tags',timeout=10).json()['models'] if m['name']==p.MODEL)
    p.WORK.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(p.WORK/'collector.lock.sqlite',timeout=0)) as lock:
        lock.execute('BEGIN EXCLUSIVE')
        dbpath=p.WORK/'progress.sqlite'
        if dbpath.exists():
            with closing(sqlite3.connect(dbpath)) as db:
                p.audit(db,{r[0] for r in allrows})
                sigs=db.execute('SELECT signature FROM provenance').fetchall()
                before=signature(rows,old,digest)
                after=signature(allrows,old,digest)
                if sigs==[(before,)]:
                    with db:
                        db.execute('DELETE FROM provenance')
                        db.execute('INSERT INTO provenance VALUES (?)',(after,))
                elif sigs!=[(after,)]:
                    raise ValueError('Checkpoint provenance mismatch')
        print('Eligible',len(allrows),'existing',len(old),flush=True)
        p.queue=lambda:(allrows,old)
        args=argparse.Namespace(limit=len(allrows),total=len(old)+len(allrows),hours=11,audit=False)
        with p.awake(False):
            p.run(args)
if __name__=='__main__':
    main()
