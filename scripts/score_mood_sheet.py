"""Score an independently filled listener sheet against frozen Top-2 predictions."""
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import f1_score

base = Path('reports/audio_mood_experiments/audit')
labels = ['Buồn', 'Vui', 'Thư giãn', 'Năng động', 'Hoài niệm', 'Lãng mạn', 'Căng thẳng', 'Trang nghiêm']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def score(path):
    predictions = {r['track_id']: r for r in read(base/'review100.csv')}
    seen, truth = set(), []
    outputs = {'previous': [], 'neighbors': []}
    for row in read(path):
        t = row['track_id']
        if t not in predictions or t in seen:
            raise ValueError(f'Unknown or duplicate ID {t}')
        seen.add(t)
        if row['uncertain'].strip() == '1' or not row['labels'].strip():
            continue
        if row['uncertain'].strip() not in ('', '0'):
            raise ValueError(f'Use 0/1 for uncertain: {t}')
        chosen = {x.strip() for x in row['labels'].split('|')}
        if not chosen.issubset(labels):
            raise ValueError(f'Unknown mood {t}: {chosen}')
        truth.append([x in chosen for x in labels])
        for k in outputs:
            top = predictions[t][k].split(' / ')[:2]
            if not set(top).issubset(labels):
                raise ValueError(top)
            outputs[k].append([x in top for x in labels])
    support = dict(zip(labels, map(sum, zip(*truth))))
    result = dict(n=len(truth), support=support)
    if truth:
        for k, pred in outputs.items():
            result[k] = dict(micro=f1_score(truth, pred, average='micro', zero_division=0),
                             macro8=f1_score(truth, pred, average='macro', zero_division=0)
                             if min(support.values()) else None)
    return result


if __name__ == '__main__':
    print(json.dumps(score(Path(sys.argv[1])), ensure_ascii=False, indent=2))
