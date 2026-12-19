"""Train-only supported catalog. Original Full remains available."""
from pathlib import Path
from collections import Counter
import json
from split import make_matrix
def create(rows,queries,idx,root):
 root.mkdir(parents=True,exist_ok=True)
 counts=Counter(i for p in rows if p['split']=='train' for i in p['track_ids'])
 active={i for i,n in counts.items() if n>=2}
 def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
 ids={}
 for part in ['train','val','test']:
  subset=[]
  for p in rows:
   if p['split']!=part:continue
   tracks=[i for i in p['track_ids'] if i in active]
   if tracks:subset.append(dict(p,track_ids=tracks))
  ids[part]=[p['playlist_id'] for p in subset]
  from scipy.sparse import save_npz
  save_npz(root/(part+'.npz'),make_matrix(subset,idx))
 dump(root/'playlist_ids.json',ids)
 dump(root/'train_track_ids.json',sorted(active))
 out=[];totals=Counter();kept=Counter()
 for q in queries:
  if q['task']!='main':continue
  part=q['split']
  totals[part]+=len(q['target_ids'])
  sub={k:[i for i in q[k] if i in active] for k in ['seed_ids','excluded_ids','target_ids']}
  kept[part]+=len(sub['target_ids']) if sub['seed_ids'] else 0
  if sub['seed_ids'] and sub['target_ids']:
   out.append(dict(q,**sub,original_target_count=len(q['target_ids'])))
 with (root/'queries.jsonl').open('w',encoding='utf8') as f:
  for q in out:print(json.dumps(q,ensure_ascii=False),file=f)
 return dict(items=len(active),min_train_support=min(counts[i] for i in active),singleton_fraction=0,cold_fraction=0,original_targets=dict(totals),retained_targets_in_usable_queries=dict(kept),queries=dict(Counter(q['split'] for q in out)))
