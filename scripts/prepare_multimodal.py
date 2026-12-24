"""Build a separate release without overwriting the V7 input files."""
import hashlib, json, shutil
from pathlib import Path
import numpy as np
from scipy.sparse import save_npz
from threadpoolctl import threadpool_limits
from load_data import load_catalog,load_split
from scripts.evaluate_audio_lyrics_joint import merged_audio
from recommendation.models.als import ImplicitALS
from recommendation.models.two_tower import TwoTower

OUT=Path('reports/multimodal')
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build():
    backup=Path('.work/v7_before_multimodal')
    backup.mkdir(exist_ok=False)
    for name in ('data','reports/zing_only','reports/lyrics_comparison/serving.json','reports/current_evaluation','recommendation/recommender.py','recommendation/models/content_cosine.py','reports/audio_mood_experiments/audit/mood_selected.json'):
        src=Path(name)
        dst=backup/src
        dst.parent.mkdir(exist_ok=True,parents=True)
        if src.is_dir(): shutil.copytree(src,dst)
        else: shutil.copy2(src,dst)
    OUT.mkdir(exist_ok=False)
    tracks,v,m=load_catalog()
    ids=np.array([r['track_id'] for r in tracks])
    mats,mp,queries=load_split()
    assert len(set(sum(mp.values(),[])))==sum(map(len,mp.values()))
    train=mats['train']
    a,mask,stats=merged_audio(tracks,Path('.work/audio_eval_inputs'),train)
    ix=np.flatnonzero(mask & m['lyrics'])
    sub=ids[ix].tolist()
    assert len(sub)==12728 and set(sub)==set(json.loads(Path('reports/audio_mood_experiments/audit/mood_selected.json').read_text()))
    assert sub==json.loads(Path('.work/audio_lyrics_subset/track_ids.json').read_text())
    assert np.allclose(a[ix],np.load('.work/audio_lyrics_subset/audio.npy'))
    assert np.array_equal(v['lyrics'][ix],np.load('.work/audio_lyrics_subset/lyrics.npy'))
    np.savez_compressed(OUT/'audio.npz',ids=ids,audio=a,mask=mask)
    subset=set(sub)
    info=dict(audio=stats,lyrics=int(m['lyrics'].sum()),intersection=len(ix),manifest=digest('data/manifest.json'),audio_hash=digest(OUT/'audio.npz'),splits={})
    for s,x in mats.items():
        y=x[:,ix].tocsr()
        keep=y.getnnz(1)>=(2 if s=='train' else 1)
        y=y[keep]
        save_npz(OUT/(s+'.npz'),y)
        info['splits'][s]=dict(playlists=int(keep.sum()),pairs=y.nnz)
        (OUT/(s+'_ids.json')).write_text(json.dumps(np.array(mp[s])[keep].tolist()))
        if s=='train': fitted=y
    (OUT/'subset_ids.json').write_text(json.dumps(sub))
    with (OUT/'queries.jsonl').open('w') as f:
        for q in queries:
            seeds=[t for t in q['seed_ids'] if t in subset]
            targets=[t for t in q['target_ids'] if t in subset]
            if seeds and targets:
                f.write(json.dumps(dict(q,seed_ids=seeds,excluded_ids=seeds,target_ids=targets))+'\n')
    warm=fitted.multiply(fitted.getnnz(0)>=2).tocsr()
    warm.eliminate_zeros()
    warm=warm[warm.getnnz(1)>0]
    save_npz(OUT/'warm.npz',warm)
    cfg=json.loads(Path('reports/zing_only/config.json').read_text())['settings']
    print(info,flush=True)
    als=ImplicitALS(warm,sub,factors=cfg['m2']['best_factors'],**cfg['m2']['settings'])
    np.savez(OUT/'als.npz',ids=sub,songs=als.songs,base=als.base,active=als.active)
    tower=TwoTower(sub,np.asarray(v['emotion'])[ix],m['emotion'][ix])
    info['loss']=[]
    for epoch in range(cfg['m4']['best_epoch']):
        loss,n=tower.fit_epoch(fitted,256,.001,.1)
        info['loss'].append(loss)
        print(epoch+1,n,loss,flush=True)
    np.savez(OUT/'tower.npz',track_ids=sub,weights=tower.weights,epoch=epoch+1)
    (OUT/'manifest.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1): build()
