"""Diagnostic only. Exclude shared train playlists and credited artists."""
import csv,json,re
import numpy as np
from load_data import BASE,load_catalog
def main():
    tracks,v,_=load_catalog()
    idx={r['track_id']:i for i,r in enumerate(tracks)}
    with (BASE.parent/'reports/review/mood_pilot.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['track_id'] in idx]
    support={k:len(set.union(*(set(r['train_playlist_ids'].split('|')) for r in rows if r['weak_mood']==k))) for k in sorted({r['weak_mood'] for r in rows})}
    rows=[r for r in rows if support[r['weak_mood']]>=2]
    indices=[idx[r['track_id']] for r in rows]
    assert len(set(indices))==len(indices)
    groups=[set(r['train_playlist_ids'].split('|')) for r in rows]
    artists=[set(re.split(r'\s*(?:,|&|;| feat\. | ft\. )\s*',tracks[i]['artist'].casefold())) for i in indices]
    labels,y,counts=np.unique([r['weak_mood'] for r in rows],return_inverse=True,return_counts=True)
    allowed=np.array([[a.isdisjoint(b) and g.isdisjoint(h) for b,h in zip(artists,groups)] for a,g in zip(artists,groups)])
    n=allowed @ np.eye(len(labels),dtype=np.float32)[y]
    valid=n.min(axis=1)>0
    report=dict(playlist_support=support,classes=dict(zip(labels,counts.tolist())),evaluated=int(valid.sum()),excluded=int((~valid).sum()),source='weak_mood from train playlist titles, not human ratings',method='Highest mean cosine per class, excluding same playlist or shared artist, require all classes')
    for k,name in [('emotion','Song Text Embedding'),('summary','Summary')]:
        x=v[k][indices]
        scores=((x@x.T)*allowed)@np.eye(len(labels),dtype=np.float32)[y]/np.maximum(n,1)
        pred=scores.argmax(axis=1)
        cm=np.zeros((len(labels),len(labels)),int)
        np.add.at(cm,(y[valid],pred[valid]),1)
        report[name]=dict(confusion=cm.tolist(),balanced_accuracy=float(np.mean(np.diag(cm)/cm.sum(1))),accuracy=float(np.mean(pred[valid]==y[valid])))
    print(report)
    (BASE.parent/'reports/zing_only/mood.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    main()
