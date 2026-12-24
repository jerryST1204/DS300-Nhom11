"""Extend frozen VieMuse evaluation without training on held-out playlists."""
import argparse
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from scripts.collection.collect import get, parse, ident

OUT = Path('reports/expanded_12k')
FRESH = Path('reports/final_12k/fresh')

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()] if p.exists() else []

def write(p, obj):
    with p.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def ordered(ids, pid):
    return sorted(ids, key=lambda t: hashlib.sha256((pid+':'+t).encode()).digest())

def catalog():
    return read(Path('reports/multimodal/subset_ids.json'))

def prepare():
    from scipy.sparse import load_npz
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Protocol already frozen')
    ids=catalog(); ix={t:i for i,t in enumerate(ids)}
    support=load_npz('reports/multimodal/train.npz').getnnz(axis=0)
    playlists=lines(Path('data/processed/playlists.jsonl'))
    original=lines(Path('data/splits/full/queries.jsonl'))
    blocked_sets=[(p['playlist_id'],set(p['track_ids']) & ix.keys()) for p in playlists]
    blocked={pid for pid,_ in blocked_sets}
    for name in ('plan.json','extension_plan.json'):
        blocked.update(ident(u) for u in read(FRESH/name)['urls'])
    for p in Path('source').rglob('*.jsonl'):
        if p.name in ('collected.jsonl','train_extra.jsonl','playlists.jsonl','test.jsonl'):
            blocked.update(r['playlist_id'] for r in lines(p) if 'playlist_id' in r)
    extras={}
    for split,goal in [('val',124),('test',147)]:
        used={q['playlist_id'] for q in original if q['split']==split and set(q['seed_ids'])<=ix.keys() and set(q['target_ids']) & ix.keys()}
        candidates=[p for p in playlists if p['split']==split and p['playlist_id'] not in used]
        candidates.sort(key=lambda p:hashlib.sha256(('viemuse-expand-internal:'+p['playlist_id']).encode()).digest())
        selected=[]
        for p in candidates:
            pid=p['playlist_id']; tracks=set(p['track_ids']) & ix.keys()
            if len(tracks)<4: continue
            if any(other!=pid and s and len(tracks&s)/len(tracks|s)>=.9 for other,s in blocked_sets): continue
            order=ordered(tracks,'internal:'+pid)
            selected.append(dict(playlist_id=pid,split=split,seed_ids=order[:3],target_ids=order[3:]))
            if len(selected)>=goal: break
        extras[split]=selected
        print(split,'existing',len(used),'supplemental',len(selected),flush=True)
    write(OUT/'internal_supplement.json',extras)
    root=get('https://zingmp3.vn/sitemaps/sitemap.xml').text
    children=[html.unescape(x) for x in re.findall(r'<loc>([^<]*playlists-official[^<]*)</loc>',root)]
    urls=set()
    for c in children:
        urls.update(html.unescape(x) for x in re.findall(r'<loc>(https://zingmp3.vn/playlist/[^<]+)</loc>',get(c).text))
    byid={ident(u):u for u in sorted(urls) if ident(u) not in blocked}
    ordered_urls=sorted(byid.values(),key=lambda u:hashlib.sha256(('viemuse-expand-fresh-1:'+ident(u)).encode()).digest())[:3000]
    write(OUT/'protocol.json',dict(urls=ordered_urls,rule='Fixed hash order of unseen public official playlist IDs; no model tuning on test.',
        min_tracks=4,jaccard=0.9,seeds=3,fresh_goal=300,cold_goal=50,internal_goals=dict(val=200,test=200),
        cold_definition='At least one target with zero occurrences in frozen training matrix; count distinct playlists.',
        note='Internal supplements use original split, reconstructed seeds, and remain separate from original scores.'))
    print('Frozen public URLs',len(ordered_urls),flush=True)

def collect():
    urls=read(OUT/'protocol.json')['urls']; log=OUT/'observations.jsonl'
    done={r['requested_id'] for r in lines(log)}
    todo=[u for u in urls if ident(u) not in done]
    # The shared get() rate limit and access restrictions remain in force.
    with log.open('a',encoding='utf8') as f, ThreadPoolExecutor(max_workers=3) as pool:
        for u,row in pool.map(lambda u:(u,parse(u)),todo):
            print(json.dumps(dict(requested_id=ident(u),playlist=row),ensure_ascii=False),file=f,flush=True)
            done.add(ident(u))
            if len(done)%100==0: print('checked',len(done),'/',len(urls),flush=True)
    print('Collection complete',len(done),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['prepare','collect']); args=ap.parse_args()
    globals()[args.mode]()
