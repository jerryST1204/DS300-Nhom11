"""Evaluate the frozen selected classifier against new, independently labeled tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.evaluate_listen100 import BASE, KEYS, read
from scripts.select_mood_classifier import features, fit_predict, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('training', type=Path)
    p.add_argument('holdout', type=Path)
    args = p.parse_args()
    train, test = read(args.training), read(args.holdout)
    ids = [r['track_id'] for r in train + test]
    assert len(ids) == len(set(ids)), 'Duplicate or overlapping tracks'
    sub = Path('.work/audio_lyrics_subset')
    index = {t:i for i,t in enumerate(json.loads((sub/'track_ids.json').read_text()))}
    ix = [index[t] for t in ids]
    a, l = np.load(sub/'audio.npy')[ix], np.load(sub/'lyrics.npy')[ix]
    with np.load('.work/mood_calibration/scores.npz') as z:
        assert [z['ids'][i] for i in ix] == ids
        baseline = z['descriptions_only'][ix]
    selection = json.loads((BASE/'audit/model_selection.json').read_text(encoding='utf8'))
    cfg = selection['selected']
    config = (cfg['kind'], cfg['C'])
    def parse(row, field, uncertain):
        raw = row.get(field, '').strip()
        if row.get(uncertain, '').strip() != '0' or not raw:
            return None
        labels = {s.strip().lower() for s in raw.split(',') if s.strip()}
        if labels - set(KEYS):
            raise ValueError(f"Unknown labels {row['track_id']}: {labels-set(KEYS)}")
        return [k in labels for k in KEYS]
    results = dict(config=cfg, protocol='Frozen LR/SVM choice; refit on all valid original labels per annotator. '
                   'New targeted sample is enriched by predicted mood, not representative of catalog. Top-2. '
                   'Artist overlap reported; predictions evaluated separately for each annotator.', listeners={})
    for who in ('1','2'):
        original = {'1':'A', '2':'B'}[who]
        old = [(i,parse(r,'labels_'+original,'uncertain_'+original)) for i,r in enumerate(train)]
        new = [(len(train)+i,parse(r,'labels_'+who,'uncertain_'+who)) for i,r in enumerate(test)]
        old = [(i,y) for i,y in old if y is not None]
        new = [(i,y) for i,y in new if y is not None]
        if not old or not new:
            results['listeners'][who] = dict(train=len(old),test=len(new))
            continue
        tr, te = np.array([i for i,_ in old]), np.array([i for i,_ in new])
        y = np.zeros((len(ids),len(KEYS)), dtype=int)
        y[tr] = [v for _,v in old]
        truth = np.array([v for _,v in new])
        x = features(a,l,tr)
        pred = fit_predict(x,y,tr,te,config)
        base = np.argsort(np.argsort(-baseline[te],axis=1),axis=1)<2
        artist = lambda r:r['artist'].split(',')[0].strip().casefold()
        seen = {artist(train[i]) for i in tr}
        unseen = np.array([artist(test[i-len(train)]) not in seen for i in te])
        report = dict(train=len(tr),test=len(te),unseen_artist=int(unseen.sum()),
                      selected=metrics(truth,pred), current=metrics(truth,base))
        if unseen.any():
            report['unseen_artist_metrics'] = dict(selected=metrics(truth[unseen],pred[unseen]),
                                                    current=metrics(truth[unseen],base[unseen]))
        results['listeners'][who] = report
    out = BASE/'audit/targeted_evaluation.json'
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    for who,r in results['listeners'].items():
        print(who, r['train'],r['test'],r.get('unseen_artist'),
              {k:(round(r[k]['micro'],4),round(r[k]['macro8'],4)) for k in ('selected','current') if k in r})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
