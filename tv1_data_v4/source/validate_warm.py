"""Verify the Warm projection and report retained test targets."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import load_npz
def lines(p):return list(map(json.loads,p.read_text(encoding='utf8').splitlines()))
def check(root):
 base=root/'data'
 ids=json.loads((base/'processed/track_ids.json').read_text(encoding='utf8'))
 full=base/'splits/full'
 warm=base/'splits/warm'
 f=load_npz(full/'train.npz')
 w=load_npz(warm/'train.npz')
 support=f.getnnz(axis=0)
 active=set(np.flatnonzero(support>=2))
 actual=set(w.indices)
 assert active==actual
 assert np.all(w.getnnz(axis=0)[list(active)]>=2)
 mapping=json.loads((warm/'playlist_ids.json').read_text(encoding='utf8'))
 for split in ['train','val','test']:
  a=load_npz(warm/(split+'.npz'))
  assert a.shape==(len(mapping[split]),len(ids))
  assert set(a.indices)<=active
 qfull=[q for q in lines(full/'queries.jsonl') if q['task']=='main' and q['split']=='test']
 qw=[q for q in lines(warm/'queries.jsonl') if q['split']=='test']
 targets=sum(len(q['target_ids']) for q in qfull)
 kept=sum(len(q['target_ids']) for q in qw)
 active_ids={ids[i] for i in active}
 assert all(i in active_ids for q in qw for i in q['target_ids'])
 print(f'PASS: Warm support >=2; test target coverage {kept}/{targets}')
if __name__=='__main__':check(Path(__file__).resolve().parent)
