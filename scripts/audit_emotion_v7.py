"""Inspect current features and similarity on validation only. No changes to data."""
import csv
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from load_data import BASE, load_catalog, load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from recommendation.models.content_cosine import ContentCosine

OUT = BASE.parent / 'reports/emotion_audit'


def main():
    OUT.mkdir(exist_ok=True)
    tracks, vectors, masks = load_catalog()
    ids = [t['track_id'] for t in tracks]
    ix = {t:i for i,t in enumerate(ids)}
    val = [q for q in load_split()[2] if q['split']=='val']
    artists = [{a.strip().casefold() for a in t['artist_normalized'].split(',') if a.strip()} for t in tracks]
    x, y = [np.asarray(vectors[k]) for k in ('emotion','summary')]
    assert x.shape == y.shape == (len(ids),1024)
    norms = np.linalg.norm(x,axis=1)
    hashes = defaultdict(list)
    for i, row in enumerate(x):
        hashes[hashlib.sha256(row.tobytes()).digest()].append(i)
    dup = [g for g in hashes.values() if len(g)>1]
    def different(g):
        return len({(tracks[i]['title'],tracks[i]['artist']) for i in g})>1
    audit = dict(rows=len(ids),dims=x.shape[1],mask=int(masks['emotion'].sum()),
        nonfinite_rows=int((~np.isfinite(x).all(axis=1)).sum()),zero=int((norms==0).sum()),
        norm_range=[float(norms.min()),float(norms.max())],nonunit=int((abs(norms-1)>1e-4).sum()),
        unique=len(hashes), duplicate_groups=len(dup), rows_in_groups=sum(map(len,dup)),
        groups_different_title_or_artist=sum(map(different,dup)))
    with (OUT/'duplicates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['group','track_id','title','artist','different_metadata'])
        for n,g in enumerate(dup,1):
            for i in g:
                w.writerow([n,ids[i],tracks[i]['title'],tracks[i]['artist'],different(g)])
    assert audit['nonunit']==audit['nonfinite_rows']==0 and masks['summary'].all()
    rng = np.random.default_rng(42)
    a = rng.integers(0,len(x),50000)
    b = (a+rng.integers(1,len(x),len(a)))%len(x)
    def similarity(matrix):
        return np.concatenate([np.einsum('ij,ij->i',matrix[u],matrix[v]) for u,v in
                               zip(np.array_split(a,100),np.array_split(b,100))])
    u,v=similarity(x), similarity(y)
    audit['pairs']=dict(n=len(u),pearson=float(np.corrcoef(u,v)[0,1]),
                        spearman=float(spearmanr(u,v).statistic))
    rules = {'thư giãn':'chill|thư giãn','buồn':'buồn|thất tình','vui':'vui vẻ|niềm vui|vui tươi',
             'năng động':'năng lượng|sôi động','lãng mạn':'lãng mạn','hoài niệm':'hoài niệm|hoài cổ'}
    playlists = [p for p in map(json.loads,(BASE/'processed/playlists.jsonl').read_text(encoding='utf8').splitlines()) if p['split']=='val']
    assert {q['playlist_id'] for q in val}=={p['playlist_id'] for p in playlists}
    themes=[]
    for p in playlists:
        title=p['title'].casefold()
        if title.startswith(('artist\'s story','những bài hát hay nhất của')):
            continue
        labels=[k for k,pattern in rules.items() if re.search(r'\b('+pattern+r')\b',title)]
        if len(labels)==1:
            themes.append((labels[0],p['playlist_id'],{ix[t] for t in p['track_ids']}))
    mood=[]
    for label,pid,group in themes:
        delta=[]
        for i in sorted(group):
            same,other=set(),set()
            for key,source,items in themes:
                if source!=pid:
                    (same if key==label else other).update(items)
            def eligible(items):
                return sorted(j for j in items-group if artists[j] and artists[i].isdisjoint(artists[j]))
            pos,neg=eligible(same-other),eligible(other-same)
            if pos and neg and artists[i]:
                delta.append([float(np.mean(z[pos]@z[i])-np.mean(z[neg]@z[i])) for z in (x,y)])
        if delta:
            mood.append(dict(label=label,playlist=pid,n=len(delta),emotion=float(np.mean(delta,axis=0)[0]),
                             summary=float(np.mean(delta,axis=0)[1])))
    audit['mood_details']=mood
    audit['weak_mood_gap']={k:float(np.mean([p[k] for p in mood])) for k in ('emotion','summary')}
    model=ContentCosine(ids,vectors,masks)
    outcomes=[]
    for q in val:
        top={}
        row={}
        for key,features,w in [('emotion',['emotion'],None),('summary',['summary'],None),
                               ('joint',['emotion','summary'],None),('active',['emotion','summary','lyrics'],.1)]:
            rec=model.recommend(q['seed_ids'],features,lyrics_weight=w)
            rank=[r['track_id'] for r in top_100(rec,q['excluded_ids'],ix)]
            top[key]=rank
            row[key]=[ndcg_at_k(rank,q['target_ids'],10),recall_at_k(rank,q['target_ids'],100)]
        row['overlap']=[len(set(top['emotion'][:n]) & set(top['summary'][:n]))/n for n in (10,100)]
        outcomes.append(row)
    audit['val_queries']=len(outcomes)
    audit['val_means']={k:np.mean([r[k] for r in outcomes],axis=0).tolist() for k in outcomes[0]}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    del audit['mood_details']
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
