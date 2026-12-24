"""Score completed blinded judgments; omit queries with incomplete ratings."""
import csv
import json
from math import log2
from pathlib import Path

import numpy as np

from assistant.score_relevance import paired

ROOT = Path('reports/final_12k/listening_study')


def main():
    key = json.loads((ROOT/'private_key.json').read_text(encoding='utf8'))
    grades = {}
    with (ROOT/'ratings.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            q, t, g = row['query_id'], row['track_id'], row['grade'].strip()
            if q not in key or t not in set(sum(key[q].values(), [])) or (q, t) in grades:
                raise ValueError(f'Invalid or repeated pair {q}, {t}')
            if g and g not in ('0', '1', '2'):
                raise ValueError(f'Invalid grade {g}')
            grades[q, t] = int(g) if g else None
    scores = {name: [] for name in ('V7 restricted', 'VieMuse 12k')}
    for q, methods in key.items():
        pool = set(sum(methods.values(), []))
        if any(grades.get((q, t)) is None for t in pool):
            continue
        def dcg(vals):
            return sum((2**v - 1)/log2(i + 2) for i, v in enumerate(vals[:10]))
        ideal = dcg(sorted((grades[q, t] for t in pool), reverse=True))
        if not ideal:
            continue
        for name, ranking in methods.items():
            scores[name].append(dcg([grades[q, t] for t in ranking])/ideal)
    n = len(scores['V7 restricted'])
    result = {'complete_nonzero_queries': n, 'total_queries': len(key),
              'protocol': 'Pooled top-10 judgments, graded 0–2. Excludes incomplete and all-zero queries.'}
    if n:
        a, b = (np.array(v) for v in scores.values())
        result.update(ndcg10={k: float(np.mean(v)) for k, v in scores.items()},
                      paired_new_minus_old=paired(b, a))
    (ROOT/'scores.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result)


if __name__ == '__main__':
    main()
