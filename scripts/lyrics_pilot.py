"""Validation of topic retrieval on a fixed common catalog. No playlist targets."""
import csv,hashlib,json,random,time
from unittest.mock import patch
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import BASE,load_vectors
from assistant.engine import MusicEngine
from assistant import lyrics
from assistant.seeds import matches
from assistant.semantic import vectors

OUT=BASE.parent/'reports/zing_only/lyrics_pilot'
CASES=BASE.parent/'assistant/tests/lyrics50.json'

class Blend:
    def __init__(self,a,b):
        self.a,self.b=a,b
    def __matmul__(self,x):
        return (self.a@x+self.b@x)*.5

def main():
    OUT.mkdir(exist_ok=True)
    cases=json.loads(CASES.read_text(encoding='utf8'))
    assert len(cases)==50 and len(set(c['text'] for c in cases))==50
    engine=MusicEngine()
    ids,mat,song=lyrics.index()
    meta=load_vectors(BASE/'embeddings','summary')[[engine.finder.lookup[t] for t in ids]]
    assert meta.shape==mat.shape and np.allclose(np.linalg.norm(meta,axis=1),1,atol=1e-4)
    methods=dict(Metadata=meta,Lyrics=mat,Combined=Blend(meta,mat))
    rng=random.Random(42)
    vectors(('khởi động',))
    results=[]
    form=[]
    for i,c in enumerate(cases,1):
        order=list(methods)
        rng.shuffle(order)
        runs={}
        for name in order:
            vectors.cache_clear()
            with patch.object(lyrics,'index',return_value=(ids,methods[name],song)):
                session=engine.session()
                start=time.perf_counter()
                r=engine.reply(session,c['text'])
                ms=(time.perf_counter()-start)*1000
            assert r['mode']=='Lyrics' and not r['fallback'],r['message']
            predicted=r['lyrics_request']
            codes=[x['track_id'] for x in r['items']]
            assert len(set(codes))==len(codes) and set(codes)<=set(ids)
            bad=[t for t in codes if not matches(engine.finder.rows[engine.finder.lookup[t]],c['hard'])]
            runs[name]=dict(ids=codes,ms=ms,violations=bad,status=r['status'],message=r['message'],
                parse_ok=predicted['query']==c['topic'] and r['hard_constraints']==c['hard'])
        results.append(dict(id=i,**c,runs=runs))
        candidates=sorted({t for run in runs.values() for t in run['ids']})
        rng.shuffle(candidates)
        for t in candidates:
            row=engine.model.metadata(t)
            form.append([i,c['text'],t,row['title'],row['artist'],row['zing_url'] or '', '', ''])
        if i%10==0: print(i,flush=True)
    metrics={}
    for name in methods:
        rows=[r['runs'][name] for r in results]
        n=[len(r['ids']) for r in rows]
        ms=[r['ms'] for r in rows]
        metrics[name]=dict(nonempty=sum(x>0 for x in n),full=sum(x==10 for x in n),items=sum(n),
            filtered_items=sum(n[-5:]),violations=sum(len(r['violations']) for r in rows),
            p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),parsed=sum(r['parse_ok'] for r in rows))
    print(metrics,len(form))
    out=dict(catalog=len(ids),queries_sha256=hashlib.sha256(CASES.read_bytes()).hexdigest(),
             manifest_sha256=hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),
             metrics=metrics,results=results)
    (OUT/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (OUT/'blind_template.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['query_id','query','track_id','title','artist','url','score','note'])
        w.writerows(form)

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
