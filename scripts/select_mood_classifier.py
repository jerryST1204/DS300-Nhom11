"""Select LR/SVM on artist-disjoint validation; optionally score a new listening sheet."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from scripts.evaluate_listen100 import BASE, KEYS, read

CONFIGS = [(kind, c) for kind in ('LR', 'SVM') for c in (.1, 1., 10.)]


def features(a, l, train):
    parts = []
    for x in (a, l):
        scaler = StandardScaler().fit(x[train])
        z = scaler.transform(x)
        pca = PCA(n_components=min(8, len(train)-1, x.shape[1]), svd_solver='full').fit(z[train])
        parts.append(pca.transform(z))
    x = np.column_stack(parts)
    return StandardScaler().fit(x[train]).transform(x)


def fit_predict(x, y, train, test, config):
    kind, c = config
    scores = np.zeros((len(test), len(KEYS)))
    for k in range(len(KEYS)):
        if len(np.unique(y[train,k])) < 2:
            scores[:,k] = y[train,k].mean()
            continue
        model = (LogisticRegression(C=c, class_weight='balanced', max_iter=1000)
                 if kind == 'LR' else SVC(C=c, kernel='rbf', class_weight='balanced', gamma='scale'))
        model.fit(x[train], y[train,k])
        scores[:,k] = model.decision_function(x[test])
    return np.argsort(np.argsort(-scores, axis=1), axis=1) < 2


def metrics(y, pred):
    p, r, f, n = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    return dict(micro=float(f1_score(y,pred,average='micro',zero_division=0)), macro8=float(f.mean()),
                per_label={k:dict(precision=float(a),recall=float(b),f1=float(c),support=int(d))
                           for k,a,b,c,d in zip(KEYS,p,r,f,n)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('listeners', type=Path)
    p.add_argument('--holdout', type=Path)
    args = p.parse_args()
    rows = read(args.listeners)
    sub = Path('.work/audio_lyrics_subset')
    ids = json.loads((sub/'track_ids.json').read_text())
    lookup = {t:i for i,t in enumerate(ids)}
    assert len({r['track_id'] for r in rows}) == len(rows)
    artists = np.array([r['artist'].split(',')[0].strip().casefold() for r in rows])
    indices = np.arange(len(rows))
    trainval, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=3008).split(indices, groups=artists))
    tr, va = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=3009).split(trainval,groups=artists[trainval]))
    train, val = trainval[tr], trainval[va]
    assert not (set(artists[train]) & set(artists[val]) or set(artists[trainval]) & set(artists[test]))
    extra = read(args.holdout) if args.holdout else []
    assert len({r['track_id'] for r in extra}) == len(extra)
    assert not ({r['track_id'] for r in extra} & {r['track_id'] for r in rows})
    allrows = rows + extra
    ix = [lookup[r['track_id']] for r in allrows]
    a, l = np.load(sub/'audio.npy')[ix], np.load(sub/'lyrics.npy')[ix]
    output = dict(protocol='Artist-grouped fixed 60/20/20 approximate split. Select mean validation Macro F1 across listeners; '
                  'refit train+validation for internal test and optional new holdout. Previous 100 used in earlier exploration.',
                  split={k:[rows[i]['track_id'] for i in v] for k,v in [('train',train),('validation',val),('test',test)]},
                  listeners={})
    validation = {}
    contexts = {}
    for person in 'AB':
        valid = np.array([r['uncertain_'+person]=='0' and bool(r['labels_'+person].strip()) for r in rows])
        labels = [{s.strip().lower() for s in r['labels_'+person].split(',') if s.strip()} for r in rows]
        assert all(s <= set(KEYS) for s in labels)
        y = np.array([[k in s for k in KEYS] for s in labels], dtype=int)
        t, v, te = train[valid[train]], val[valid[val]], test[valid[test]]
        if not len(t) or not len(v) or not len(te):
            raise ValueError('Insufficient labeled split')
        x = features(a,l,t)
        scores = {}
        for cfg in CONFIGS:
            scores[str(cfg)] = metrics(y[v],fit_predict(x,y,t,v,cfg))
            validation.setdefault(cfg, []).append(scores[str(cfg)]['macro8'])
        contexts[person] = (y, np.flatnonzero(valid), te)
        output['listeners'][person] = dict(validation=scores)
    best = max(CONFIGS, key=lambda c:(np.mean(validation[c]), -CONFIGS.index(c)))
    output['selected'] = dict(kind=best[0], C=best[1])
    for person,(y, valid, te) in contexts.items():
        t = np.intersect1d(trainval,valid)
        x = features(a,l,t)
        report = output['listeners'][person]
        report['internal_test'] = metrics(y[te],fit_predict(x,y,t,te,best))
        if extra:
            # A single sheet represents one listener. Exclude uncertain/unfilled rows.
            e = [(len(rows)+i,r) for i,r in enumerate(extra) if r.get('uncertain','')=='0' and r.get('labels','').strip()]
            if e:
                labs = [{s.strip().lower() for s in r['labels'].split(',')} for _,r in e]
                assert all(s <= set(KEYS) for s in labs)
                truth = np.array([[k in s for k in KEYS] for s in labs])
                report['new_sheet'] = metrics(truth,fit_predict(x,y,t,np.array([i for i,_ in e]),best))
    out = BASE/'audit/model_selection.json'
    out.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print('Selected',best)
    for person,r in output['listeners'].items():
        print(person, 'test', {k:round(r['internal_test'][k],4) for k in ('micro','macro8')},
              'new',r.get('new_sheet',{}).get('micro','not labeled'))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
