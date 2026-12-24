"""Exploratory artist-grouped evaluation of supervised Audio/Lyrics fusion."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.evaluate_listen100 import BASE, KEYS, read


def main():
    import sys
    rows = read(Path(sys.argv[1]))
    sub = Path('.work/audio_lyrics_subset')
    ids = json.loads((sub/'track_ids.json').read_text())
    index = {t:i for i,t in enumerate(ids)}
    assert len(index) == len(ids) and len({r['track_id'] for r in rows}) == len(rows)
    a, l = np.load(sub/'audio.npy'), np.load(sub/'lyrics.npy')
    result = dict(protocol='Exploratory 5-fold GroupKFold by primary artist. Separate listeners, uncertain excluded. '
                  'Train-fold-only scaling and PCA(8), balanced logistic regression C=0.1, Top-2. '
                  'Same sample previously used for prototype selection. No independent test.', listeners={})
    for person in 'AB':
        valid = [r for r in rows if r['uncertain_'+person]=='0' and r['labels_'+person].strip()]
        ix = [index[r['track_id']] for r in valid]
        labels = [{s.strip() for s in r['labels_'+person].split(',')} for r in valid]
        assert all(s <= set(KEYS) for s in labels)
        y = np.array([[k in s for k in KEYS] for s in labels], dtype=int)
        groups = [r['artist'].split(',')[0].strip().casefold() for r in valid]
        predictions = {k:np.zeros(y.shape) for k in ('audio','lyrics','fusion')}
        for train, test in GroupKFold(n_splits=5).split(y, y, groups):
            assert set(np.array(groups)[train]).isdisjoint(np.array(groups)[test])
            features = []
            for matrix in (a[ix], l[ix]):
                scaler = StandardScaler().fit(matrix[train])
                scaled = scaler.transform(matrix)
                pca = PCA(n_components=min(8, len(train)-1, scaled.shape[1]), svd_solver='full').fit(scaled[train])
                features.append(pca.transform(scaled))
            for name, x in zip(predictions, [features[0], features[1], np.column_stack(features)]):
                scaler = StandardScaler().fit(x[train])
                x = scaler.transform(x)
                for k in range(len(KEYS)):
                    if len(np.unique(y[train,k])) < 2:
                        predictions[name][test,k] = y[train,k].mean()
                    else:
                        model = LogisticRegression(C=.1, class_weight='balanced', max_iter=1000)
                        model.fit(x[train], y[train,k])
                        predictions[name][test,k] = model.predict_proba(x[test])[:,1]
        scores = {}
        for name, prob in predictions.items():
            pred = np.argsort(np.argsort(-prob,axis=1),axis=1)<2
            _, _, f, support = precision_recall_fscore_support(y,pred,average=None,zero_division=0)
            scores[name] = dict(micro=float(f1_score(y,pred,average='micro',zero_division=0)),
                macro8=float(f.mean()), per_label={k:dict(f1=float(v),support=int(n)) for k,v,n in zip(KEYS,f,support)})
        result['listeners'][person] = dict(n=len(valid), scores=scores)
    out = BASE/'audit/supervised_crossval.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for person, r in result['listeners'].items():
        print(person, {k:(round(v['micro'],4),round(v['macro8'],4)) for k,v in r['scores'].items()})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
