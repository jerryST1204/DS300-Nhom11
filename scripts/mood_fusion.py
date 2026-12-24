"""Experimental late fusion. Run from repository root, preserving original experiments."""
import csv, json
from pathlib import Path
import numpy as np
from load_data import load_split, AUDIO_COLUMNS

OUT=Path('.work/mood_fusion')
RATIOS=(0,25,50,75,100)

def build():
    sub=Path('.work/audio_lyrics_subset')
    old=Path('.work/mood_zero_shot')
    read=lambda path: json.loads(path.read_text(encoding='utf8'))
    ids=read(sub/'track_ids.json')
    with (sub/'tracks.csv').open(encoding='utf-8-sig') as f:
        tracks=list(csv.DictReader(f))
    assert ids==read(old/'track_ids.json')==[r['track_id'] for r in tracks]
    assert len(set(ids))==len(ids)==12728 and read(sub/'manifest.json')['audio_columns']==AUDIO_COLUMNS
    meta=read(old/'manifest.json')
    labels=meta['labels']
    assert list(labels)==['sad','happy','calm','energetic','nostalgic','romantic','tense','solemn']
    a,l=[np.load(sub/(k+'.npy')) for k in ('audio','lyrics')]
    for x,d in [(a,28),(l,1024)]:
        assert x.shape==(len(ids),d) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
    raw=l@np.load(old/'prototypes.npy').T
    assert np.allclose(raw,np.load(old/'scores.npy'),atol=1e-5)
    lookup={t:i for i,t in enumerate(read(Path('data/processed/track_ids.json')))}
    train=load_split()[0]['train'].getnnz(axis=0)[[lookup[t] for t in ids]]>0
    def z(x):
        ref=x[train]
        assert np.all(ref.std(0)>1e-7)
        return (x-ref.mean(0))/ref.std(0)
    def relative(x):
        return x-x.mean(1,keepdims=True)
    lyric=z(relative(raw))
    # Descriptive proxies only. No assumed mapping from timbre to lyrical topics.
    tempo,brightness,noise=z(a[:,[0,26,27]]).T
    drive=.6*tempo+.25*brightness+.15*noise
    edge=.55*noise+.45*brightness
    audio=np.column_stack([-.4*drive-.2*brightness,.4*drive+.2*brightness,
        -.7*drive-.3*edge,drive,np.zeros(len(ids)),np.zeros(len(ids)),
        .4*drive+.6*edge,-.35*tempo-.15*brightness])
    audio/=audio[train].std()
    lyric/=lyric[train].std()
    OUT.mkdir(exist_ok=False)
    audit={}
    for w in RATIOS:
        x=audio*(w/100)+lyric*(1-w/100)
        assert x.shape==(len(ids),8) and np.isfinite(x).all()
        np.save(OUT/f'audio_{w}.npy',x)
        order=np.argsort(-x,axis=1)
        audit[w]=dict(top1=dict(zip(labels,np.bincount(order[:,0],minlength=8).tolist())),
                      close_top2=int((np.diff(np.sort(x,axis=1)[:,-2:])<.05).sum()),
                      min=float(x.min()),max=float(x.max()))
    (OUT/'track_ids.json').write_text(json.dumps(ids))
    details=dict(count=len(ids),train_count=int(train.sum()),labels=labels,audit=audit,
        method='Train-scaled relative BGE-M3 lyric scores plus heuristic audio from tempo, spectral centroid, zero crossing rate. Audio abstains on nostalgic and romantic (0). Uncalibrated.',
        human_validated=False,weak_labels_used=False)
    (OUT/'manifest.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf8')
    print(details,flush=True)

if __name__=='__main__':
    build()
