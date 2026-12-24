"""Cross-modal smoothing from acoustic neighbours in Train. No human annotations used."""
from pathlib import Path
import json, csv, sqlite3
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from load_data import load_split
from scripts.predict_mood_zero_shot import LABELS

root=Path('.work/mood_fusion')
out=Path('reports/audio_mood_experiments/audit')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def run():
    out.mkdir(exist_ok=True,parents=True)
    ids=read(root/'track_ids.json')
    assert ids==read('.work/audio_lyrics_subset/track_ids.json')==read('.work/mood_zero_shot/track_ids.json')
    all_ids=read('data/processed/track_ids.json')
    train=set(np.array(all_ids)[load_split()[0]['train'].getnnz(0)>0])
    tracks=list(csv.DictReader(open('.work/audio_lyrics_subset/tracks.csv',encoding='utf8')))
    assert ids==[t['track_id'] for t in tracks]
    a=np.load('.work/audio_lyrics_subset/audio.npy')
    l=np.load('.work/mood_zero_shot/scores.npy')
    l=l-l.mean(1,keepdims=True)
    original=np.load(root/'audio_25.npy')
    artists=np.array([t['artist'].split(',')[0].lower() for t in tracks])
    ref=np.array([i for i,t in enumerate(ids) if t in train])
    support=np.empty_like(l)
    for i in range(0,len(ids),128):
        sl=slice(i,i+128)
        sim=a[sl]@a[ref].T
        sim[artists[sl,None]==artists[ref]]= -np.inf
        j=np.argpartition(-sim,31,axis=1)[:,:32]
        assert np.isfinite(np.take_along_axis(sim,j,axis=1)).all()
        support[sl]=l[ref[j]].mean(1)
    blended=.75*l+.25*support
    assert np.isfinite(blended).all()
    np.save(root/'neighbors.npy',blended)
    sample=read(root/'sample.json')
    names=[x[0] for x in LABELS.values()]
    def top(s):return ' / '.join(names[i] for i in np.argsort(-s)[:3])
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['track_id','title','artist','previous','neighbors',*LABELS])
        for i,t in enumerate(tracks):w.writerow([ids[i],t['title'],t['artist'],top(original[i]),top(blended[i]),*blended[i]])
    with sqlite3.connect('file:.work/mood_reviews/reviews.sqlite?mode=ro',uri=True) as db:
        rows=db.execute('select track_id,labels from reviews where uncertain=0').fetchall()
    rows=[(ids.index(t),json.loads(y)) for t,y in rows if t in ids and json.loads(y)]
    report={'reviews':len(rows),'protocol':'Top 2, one row per certain review, macro over supported labels, descriptive only'}
    if rows:
        truth=np.array([[k in y for k in LABELS] for _,y in rows])
        report['support']=truth.sum(0).tolist()
        for name,x in [('previous',original),('neighbors',blended)]:
            pred=np.argsort(-x[[i for i,_ in rows]],axis=1).argsort(axis=1)<2
            report[name]=dict(micro=float(f1_score(truth,pred,average='micro',zero_division=0)),macro_supported=float(f1_score(truth,pred,average='macro',labels=np.flatnonzero(truth.any(0)),zero_division=0)))
    (out/'human.json').write_text(json.dumps(report,indent=2))
    print(report,top(blended[sample[0]]),top(blended[sample[1]]),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
