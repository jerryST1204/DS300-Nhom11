"""Replace verified legacy descriptions with title/artist embeddings from Zing."""
import json, csv, hashlib, shutil
import requests
import numpy as np
from load_data import BASE
from scripts.trace_emotion import API, OUT
root = BASE.parent
backup = root/'.work/pre_song_text'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def main():
    ids = read(BASE/'processed/track_ids.json')
    with (BASE/'processed/tracks.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert [r['track_id'] for r in rows]==ids
    selected={r['track_id'] for r in read(OUT/'with_summary.json') if r['max_abs']<=1e-5}
    ix=[i for i,t in enumerate(ids) if t in selected]
    assert len(ix)==236 and all(rows[i]['source']=='zing' for i in ix)
    digest=read(OUT/'trace.json')['digest']
    assert any(m['name']=='bge-m3:latest' and m['digest']==digest for m in requests.get(API+'tags',timeout=10).json()['models'])
    target=BASE/'manifest.json'
    meta=read(target)
    assert 'song_text' not in meta
    parts=sorted((BASE/'embeddings').glob('emotion.*.npy'))
    data=np.concatenate([np.load(p) for p in parts])
    for start in range(0,len(ix),16):
        group=ix[start:start+16]
        texts=['Bài hát: {title}. Ca sĩ: {artist}.'.format(**rows[i]) for i in group]
        r=requests.post(API+'embed',json=dict(model='bge-m3:latest',input=texts,options=dict(num_gpu=0)),timeout=180)
        r.raise_for_status()
        x=np.asarray(r.json()['embeddings'],np.float32)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        assert x.shape==(len(group),1024) and np.isfinite(x).all()
        assert np.allclose(np.max(abs(data[group]-x),axis=1),[a['max_abs'] for a in read(OUT/'matched_plain.json') if a['track_id'] in {ids[i] for i in group}],atol=1e-5)
        data[group]=x
    backup.mkdir(parents=True,exist_ok=False)
    shutil.copytree(root/'reports/zing_only', backup/'zing_only')
    for p in [target,*parts]:
        shutil.copy2(p,backup/p.name)
    for n,p in enumerate(parts):
        np.save(p,data[n*15000:(n+1)*15000])
        meta['sha256'][p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    meta['song_text']=dict(name='Song Text Embedding',storage_key='emotion',model='bge-m3',digest=digest,template='Bài hát: {title}. Ca sĩ: {artist}.',refreshed=len(ix),audit='reports/emotion_audit/with_summary.json')
    target.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('Refreshed',len(ix))
if __name__=='__main__':
    main()
