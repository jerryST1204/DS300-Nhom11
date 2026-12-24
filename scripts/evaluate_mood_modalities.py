"""Evaluate frozen descriptions with separate modalities on listener labels."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, f1_score

from scripts.evaluate_listen100 import BASE, KEYS, NAMES, read
from threadpoolctl import threadpool_limits


def main(path):
    rows = read(path)
    with np.load('.work/mood_calibration/scores.npz') as z:
        ids = z['ids'].tolist()
        prototypes = z['prototypes']
        fused = z['descriptions_only']
    lyrics = np.load('.work/audio_lyrics_subset/lyrics.npy') @ prototypes.T
    lyrics -= lyrics.mean(1, keepdims=True)
    audio = np.load('.work/mood_fusion/audio_100.npy')
    scores = dict(lyrics=lyrics, audio_proxy=audio, audio_lyrics=fused)
    index = {t:i for i,t in enumerate(ids)}
    assert len(index) == len(ids) and all(r['track_id'] in index for r in rows)
    result = dict(protocol='Top-2, separate listeners, uncertain excluded. Audio proxy uses tempo, centroid and zero crossing rate. Fusion uses 75% relative lyric scores and 25% audio-neighbor lyric scores. Exploratory sample used in prior selection.', listeners={})
    for person in 'AB':
        valid = [r for r in rows if r['uncertain_'+person] == '0' and r['labels_'+person].strip()]
        ix = [index[r['track_id']] for r in valid]
        labels = [{s.strip().lower() for s in r['labels_'+person].split(',')} for r in valid]
        assert all(s <= set(KEYS) for s in labels) and len(set(ix)) == len(ix)
        truth = np.array([[k in s for k in KEYS] for s in labels])
        report = dict(n=len(ix), methods={})
        for name, matrix in scores.items():
            pred = np.argsort(np.argsort(-matrix[ix], axis=1), axis=1) < 2
            precision, recall, f1, support = precision_recall_fscore_support(truth, pred, average=None, zero_division=0)
            report['methods'][name] = dict(micro=float(f1_score(truth, pred, average='micro', zero_division=0)),
                macro8=float(f1.mean()), per_label={k:dict(precision=float(p), recall=float(r), f1=float(f), support=int(n))
                    for k,p,r,f,n in zip(KEYS,precision,recall,f1,support)})
        result['listeners'][person] = report
    out = BASE/'audit/mood_modalities.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    # Export the selected exploratory fusion for the subset, without replacing original data.
    dest = BASE/'audit/mood_selected.json'
    dest.write_text(json.dumps({t: [KEYS[j] for j in np.argsort(-fused[i])[:2]]
                                for i,t in enumerate(ids)}, ensure_ascii=False), encoding='utf8')
    for p, report in result['listeners'].items():
        print(p, report['n'], {k:(round(v['micro'],4),round(v['macro8'],4)) for k,v in report['methods'].items()})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main(Path(sys.argv[1]))
