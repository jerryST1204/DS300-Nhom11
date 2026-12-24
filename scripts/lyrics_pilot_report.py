"""Summarize the first 100 staged rows without copying vectors or song lyrics."""
import json
import sqlite3
from collections import Counter
from scripts.lyrics_overnight import WORK, ROOT, audit, queue

def main():
    candidates,old=queue()
    db=sqlite3.connect((WORK/'progress.sqlite').as_uri()+'?mode=ro',uri=True)
    seen,_=audit(db,{t for t,_,_ in candidates})
    rows=db.execute('SELECT id,status,seconds,support,words FROM results ORDER BY rowid LIMIT 100').fetchall()
    db.close()
    if len(rows)!=100 or [r[0] for r in rows]!=[r[0] for r in candidates[:100]]:
        raise ValueError('Pilot incomplete or out of order')
    n=sum(r[1]=='success' for r in rows)
    elapsed=sum(r[2] for r in rows)
    rate=n*3600/elapsed
    report=dict(checked=len(rows),catalog_lyrics=len(old),eligible=len(candidates),statuses=dict(Counter(r[1] for r in rows)),
                min_support=min(r[3] for r in rows),max_support=max(r[3] for r in rows),
                seconds=round(elapsed,2),valid_per_hour=round(rate,1),if_8h_more=round(len(old)+n+rate*8),
                remaining_hours={k:round((k-n-len(old))/rate,2) if rate else None for k in (10000,12000)},
                old_id_overlap=len(seen&old),vector_dimension=1024)
    out=ROOT/'reports/zing_only/lyrics_blind_review'
    out.mkdir(exist_ok=True)
    (out/'pilot.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)

if __name__=='__main__':
    main()
