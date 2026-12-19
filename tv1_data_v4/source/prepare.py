import csv,json,collections,sys,hashlib,random
from pathlib import Path
B=Path('v2/release')
def readj(p):return list(map(json.loads,p.open(encoding='utf8')))
def readc(p):return list(csv.DictReader(p.open(encoding='utf8',newline='')))
def main():
 tracks=readc(B/'data/processed/tracks.csv')
 catalog={t['track_id'] for t in tracks}
 alias={t['original_id']:t['canonical_id'] for t in readc(B/'data/processed/aliases.csv')}
 old=readj(B/'data/processed/playlists.jsonl')
 queries=readj(B/'data/splits/full/queries.jsonl')
 extra=readj(Path('v4/collected.jsonl'))
 rows=list(old); seenid={p['playlist_id'] for p in old}
 sets=[]; inv=collections.defaultdict(list)
 def add(s):
  k=len(sets);sets.append(s)
  for i in s:inv[i].append(k)
 for p in old:add(set(p['track_ids']))
 accepted=[];excluded=collections.Counter();total_new=set();rawpairs=0
 for p in sorted(extra,key=lambda x:x['playlist_id']):
  if p['playlist_id'] in seenid:excluded['existing_id']+=1;continue
  if len(p['tracks'])<5:excluded['under_5_source_tracks']+=1;continue
  original={alias.get(t['track_id'],t['track_id']) for t in p['tracks']}
  total_new.update(original-catalog);rawpairs+=len(original)
  s=original&catalog
  if len(s)<3:excluded['under_3_catalog_tracks']+=1;continue
  overlap=collections.Counter(j for i in s for j in inv[i])
  if any(v/(len(s)+len(sets[j])-v)>=.9 for j,v in overlap.items()):
   excluded['near_duplicate']+=1;continue
  add(s)
  accepted.append(dict(playlist_id=p['playlist_id'],title=p['title'],url=p['url'],date=p['date'],category='supplement',track_ids=sorted(s),split='train',group_id='v4:'+p['playlist_id']))
 fresh=[]
 for p in accepted:
  bucket=int(hashlib.sha256(('ds300-v3-42:'+p['playlist_id']).encode()).hexdigest()[:8],16)%10
  p['split']='val' if bucket==0 else 'test' if bucket==1 else 'train'
  if p['split']=='train':continue
  songs=p['track_ids'].copy()
  random.Random('ds300-v3-query-42:'+p['playlist_id']).shuffle(songs)
  for task,n,b in [('main',3,3),('paired',1,5),('paired',3,5),('paired',5,5)]:
   if len(songs)>b:
    fresh.append(dict(split=p['split'],task=task,playlist_id=p['playlist_id'],seed_ids=songs[:n],excluded_ids=songs[:b],target_ids=songs[b:],requested_seeds=n))
 rows+=accepted
 counts=collections.Counter(i for p in rows for i in p['track_ids'])
 known={i for p in rows if p['split']=='train' for i in p['track_ids']}
 def cold(qs):
  target=[i for q in qs if q['task']=='main' and q['split']=='test' for i in q['target_ids']]
  return dict(unseen=sum(i not in known for i in target),total=len(target))
 stats=dict(raw=len(extra),raw_pairs=rawpairs,new_ids_outside_catalog=len(total_new),added=len(accepted),excluded=dict(excluded),playlists=len(rows),catalog=len(catalog),interactive=len(counts),pairs=sum(counts.values()),singletons=sum(n==1 for n in counts.values()),cold=cold(queries),fresh_cold=cold(fresh),all_test_cold=cold(queries+fresh),v2_singletons_repeated=sum(n==1 and counts[i]>=2 for i,n in collections.Counter(i for p in old for i in p['track_ids']).items()))
 print(json.dumps(stats,indent=2),flush=True)
 if '--save' in sys.argv:
  def lines(p,rs):
   with p.open('w',encoding='utf8') as f:
    for r in rs:print(json.dumps(r,ensure_ascii=False),file=f)
  lines(Path('v4/queries.jsonl'),queries+fresh)
  lines(Path('v4/supplement.jsonl'),accepted)
  lines(Path('v4/playlists.jsonl'),rows)
  Path('v4/stats.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':main()
