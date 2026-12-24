"""Explore lyric-only cosine on covered playlist targets vs unobserved songs."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def main():
    emb = ROOT / 'data/embeddings'
    ids = json.loads((emb / 'lyrics_track_ids.json').read_text(encoding='utf8'))
    index = {t: i for i, t in enumerate(ids)}
    x = np.load(emb / 'lyrics.npy', mmap_mode='r')
    queries = [json.loads(line) for line in (ROOT / 'data/splits/full/queries.jsonl').read_text(encoding='utf8').splitlines()]
    report = {'scope': 'Only covered songs and queries with covered seeds and targets. Other songs are unobserved, not verified negatives.'}
    with threadpool_limits(limits=1, user_api='blas'):
        for split in ('val', 'test'):
            aucs, positive, other = [], [], []
            for q in queries:
                if q['split'] != split:
                    continue
                seeds = [index[t] for t in q['seed_ids'] if t in index]
                targets = [index[t] for t in q['target_ids'] if t in index]
                if not seeds or not targets:
                    continue
                scores = x @ x[seeds].mean(axis=0)
                keep = np.ones(len(ids), dtype=bool)
                keep[seeds] = False
                y = np.zeros(len(ids), dtype=bool)
                y[targets] = True
                if not y[keep].any() or y[keep].all():
                    continue
                aucs.append(roc_auc_score(y[keep], scores[keep]))
                positive.append(scores[y & keep].mean())
                other.append(scores[~y & keep].mean())
            report[split] = dict(queries=len(aucs), mean_auc=float(np.mean(aucs)),
                                 target_cosine=float(np.mean(positive)), other_cosine=float(np.mean(other)))
    out = ROOT / 'reports/lyrics_comparison/lyric_signal_diagnostic.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
