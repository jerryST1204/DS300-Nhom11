"""Offline ablation on the frozen Audio + Lyrics subset. Run python -m scripts.mood_calibration."""
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split
from scripts.predict_mood_zero_shot import API, DIGEST, LABELS, Request, urlopen

TEXTS = {
    'sad': ['Sau chia tay, người ở lại cô đơn và đau lòng', 'Mất đi người thân yêu, chỉ còn tiếc nuối và nước mắt', 'Nỗi buồn trĩu nặng, bất lực trước điều đã mất'],
    'happy': ['Niềm vui khi gặp lại nhau, tiếng cười rộn rã', 'Hân hoan trước tin vui, lòng tràn đầy hy vọng', 'Cùng bạn bè ăn mừng, tận hưởng ngày hội đầy tiếng cười'],
    'calm': ['Tạm gác lo toan, thả lỏng và nghỉ ngơi', 'Ngắm mây trôi, nghe gió nhẹ, lòng thanh thản', 'An nhiên giữa khoảnh khắc tĩnh lặng, mọi muộn phiền lắng xuống'],
    'energetic': ['Đứng lên, chạy về phía trước, vượt qua giới hạn', 'Nhảy theo nhịp, giơ tay và cháy hết mình', 'Quyết tâm tiến lên, tràn đầy sức sống và khí thế'],
    'nostalgic': ['Nhớ lại những ngày thơ bé nơi quê nhà', 'Trở về chốn cũ, ký ức một thời ùa về', 'Bâng khuâng nhớ người xưa, năm tháng đã qua và kỷ niệm cũ'],
    'romantic': ['Rung động khi hai người trao nhau ánh mắt đầu tiên', 'Đôi tình nhân nắm tay, trao nụ hôn và lời yêu', 'Hạnh phúc bên người mình yêu, cùng hẹn ước tương lai'],
    'tense': ['Bất an chờ đợi, sợ điều nguy hiểm sắp xảy đến', 'Giằng co trong xung đột, tức giận và bức bối', 'Hoảng hốt tìm đường thoát giữa áp lực bủa vây'],
    'solemn': ['Thành kính nghiêng mình tưởng niệm người đã khuất', 'Trong giờ phút thiêng liêng, cùng trang trọng cất lời tuyên thệ', 'Lòng tôn kính và biết ơn trước sự hy sinh cao cả'],
}
sub = Path('.work/audio_lyrics_subset')
out = Path('reports/audio_mood_experiments/calibration')
work = Path('.work/mood_calibration')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def embed():
    assert list(TEXTS) == list(LABELS)
    prompts = ['Bài hát thể hiện cảm xúc: '+s+'.' for group in TEXTS.values() for s in group]
    with urlopen(API+'tags', timeout=10) as r:
        if not any(m['name']=='bge-m3:latest' and m['digest']==DIGEST for m in json.load(r)['models']):
            raise ValueError('BGE-M3 version mismatch')
    req = Request(API+'embed', json.dumps(dict(model='bge-m3:latest', input=prompts,
                  options=dict(num_gpu=0))).encode(), {'Content-Type':'application/json'})
    with urlopen(req, timeout=180) as r:
        x = np.asarray(json.load(r)['embeddings'], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    p = x.reshape(8,3,1024).mean(1)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def calibrate(x, train):
    # Shrink class-specific offsets/scales towards pooled values. No per-class quotas.
    q1, med, q3 = np.percentile(x[train], [25,50,75], axis=0)
    scale = (q3-q1)/1.349
    if np.any(scale <= 0):
        raise ValueError('Degenerate training scores')
    center = .75*med + .25*med.mean()
    divisor = .75*scale + .25*scale.mean()
    return (x-center)/divisor, dict(center=center.tolist(), divisor=divisor.tolist())


def main():
    ids = read(sub/'track_ids.json')
    rows = list(csv.DictReader((sub/'tracks.csv').open(encoding='utf8')))
    assert ids == [r['track_id'] for r in rows] == read(Path('.work/mood_fusion/track_ids.json'))
    assert ids == read(Path('.work/mood_zero_shot/track_ids.json'))
    train_ids = np.array(read(Path('data/processed/track_ids.json')))[load_split()[0]['train'].getnnz(0)>0]
    ref = np.flatnonzero(np.isin(ids, train_ids))
    artists = np.array([r['artist'].split(',')[0].lower() for r in rows])
    a = np.load(sub/'audio.npy')
    assert np.allclose(np.linalg.norm(a,axis=1),1)
    p = embed()
    x = np.load(sub/'lyrics.npy') @ p.T
    x -= x.mean(1,keepdims=True)
    new = np.empty_like(x)
    for i in range(0,len(ids),128):
        sl = slice(i,i+128)
        sim = a[sl] @ a[ref].T
        sim[artists[sl,None] == artists[ref]] = -np.inf
        j = np.argpartition(-sim,31,axis=1)[:,:32]
        assert np.isfinite(np.take_along_axis(sim,j,axis=1)).all()
        new[sl] = .75*x[sl]+.25*x[ref[j]].mean(1)
    old = np.load('.work/mood_fusion/neighbors.npy')
    adj, _ = calibrate(old,ref)
    final, params = calibrate(new,ref)
    variants = dict(previous=old, calibration_only=adj, descriptions_only=new, combined=final)
    assert all(v.shape==(len(ids),8) and np.isfinite(v).all() for v in variants.values())
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    np.savez(work/'scores.npz',ids=ids,prototypes=p,**variants)
    names = [v[0] for v in LABELS.values()]
    ranks = {k:np.argsort(-v,axis=1) for k,v in variants.items()}
    counts = np.stack([np.bincount(v[:,0],minlength=8) for v in ranks.values()],axis=1)
    with (out/'distribution.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['mood',*variants])
        for name,c in zip(names,counts):
            w.writerow([name,*c])
    with (out/'tracks.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['track_id','title','artist',*variants,'margin',*LABELS])
        for i,r in enumerate(rows):
            best,second = ranks['combined'][i,:2]
            w.writerow([ids[i],r['title'],r['artist'],*[' / '.join(names[j] for j in v[i,:3]) for v in ranks.values()],
                        final[i,best]-final[i,second],*final[i]])
    (out/'method.json').write_text(json.dumps(dict(train_count=len(ref),descriptions=TEXTS,
        digest=DIGEST,combined=params,score='Partial robust standardization, not probability',
        validated=False),ensure_ascii=False,indent=2),encoding='utf8')
    print(counts)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
