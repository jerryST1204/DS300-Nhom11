"""Read-only provenance check. Historical text is used only for local verification."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import requests

from load_data import BASE, load_vectors

ROOT = BASE.parent
OUT = ROOT / 'reports/emotion_audit'
REV = '6ec3503734571e8af169a678f40f827f33bdab8f'
API = 'http://127.0.0.1:11434/api/'


def original(name):
    return subprocess.check_output(['git', 'show', REV + ':' + name], cwd=ROOT)


def read_csv(name):
    return csv.DictReader(io.StringIO(original(name).decode('utf-8-sig')))


def main():
    OUT.mkdir(exist_ok=True)
    catalog = json.loads((BASE / 'processed/track_ids.json').read_text())
    rows = {r['track_id']: r for r in read_csv('tv1_data_v4/data/processed/tracks.csv') if r['source']=='zing'}
    assert list(rows) == catalog
    summaries = {r['track_id']:r for r in read_csv('emotion_artifacts/emotion_summaries.csv')}
    old = json.loads(original('tv1_data_v4/data/manifest.json'))
    current = np.asarray(load_vectors(BASE / 'embeddings','emotion'))
    for n in range(2):
        key = f'data/embeddings/emotion.{n:03d}.npy'
        data = original('tv1_data_v4/' + key)
        assert hashlib.sha256(data).hexdigest() == old['sha256'][key]
        assert np.array_equal(np.load(io.BytesIO(data))[:len(current)-n*15000],current[n*15000:(n+1)*15000])
    model = next(m for m in requests.get(API+'tags',timeout=10).json()['models'] if m['name']=='bge-m3:latest')
    matched = [i for i,t in enumerate(catalog) if rows[t]['huan_id'] in summaries]
    plain = sorted(set(range(len(catalog))) - set(matched))
    sample = random.Random(42).sample(plain,512)
    report = dict(revision=REV, v4_model=old['model'],same_rows=len(catalog),digest=model['digest'],
                  with_historical_summary=len(matched),other_tracks=len(plain),sample_seed=42)
    for label, indices in [('plain',sample),('with_summary',matched),('matched_plain',matched)]:
        records = []
        for start in range(0,len(indices),16):
            group = indices[start:start+16]
            texts = []
            for i in group:
                row = rows[catalog[i]]
                text = 'Bài hát: {title}. Ca sĩ: {artist}.'.format(**row)
                extra = summaries.get(row['huan_id'],{}).get('emotion_summary','').strip()
                if extra and label=='with_summary':
                    text += ' Cảm xúc: ' + extra
                texts.append(text)
            response = requests.post(API+'embed',json=dict(model=model['name'],input=texts,options=dict(num_gpu=0)),timeout=180)
            response.raise_for_status()
            x = np.asarray(response.json()['embeddings'],np.float32)
            y = current[group]
            assert x.shape == y.shape and np.isfinite(x).all()
            x /= np.linalg.norm(x,axis=1,keepdims=True)
            diff = np.max(np.abs(x-y),axis=1)
            for i,d,a,b in zip(group,diff,x,y,strict=True):
                records.append(dict(track_id=catalog[i],max_abs=float(d),
                                    cosine=float(a@b/np.linalg.norm(b))))
            if start%128==0:
                print(label,len(records),float(np.median(diff)),flush=True)
        report[label] = dict(n=len(records),within_1e_5=sum(r['max_abs']<=1e-5 for r in records),
                             cosine_99999=sum(r['cosine']>=.99999 for r in records),
                             median_max_abs=float(np.median([r['max_abs'] for r in records])),
                             min_cosine=min(r['cosine'] for r in records))
        (OUT/(label+'.json')).write_text(json.dumps(records,indent=2),encoding='utf8')
        print(report[label],flush=True)
    def matches(label):
        return {r['track_id'] for r in json.loads((OUT/(label+'.json')).read_text()) if r['max_abs']<=1e-5}
    rich,base = matches('with_summary'),matches('matched_plain')
    report['matched_breakdown']=dict(only_extra=len(rich-base),only_plain=len(base-rich),
        both=len(base & rich),unexplained=len(matched)-len(base|rich),
        plain_status={t:summaries[rows[t]['huan_id']]['summary_status'] for t in sorted(base-rich)})
    (OUT/'trace.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
