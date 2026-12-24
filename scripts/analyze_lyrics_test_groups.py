"""Analyze saved paired test rankings by actual Lyrics availability."""
import json
from pathlib import Path

import numpy as np
from load_data import load_split
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'reports/lyrics_comparison/test_lyrics_groups.json'
    if out.exists():
        raise FileExistsError(out)
    saved = json.loads((out.parent/'test_weights_0_10.json').read_text(encoding='utf8'))
    lyrics = set(json.loads((ROOT/'data/embeddings/lyrics_track_ids.json').read_text(encoding='utf8')))
    queries = [q for q in load_split()[2] if q['split'] == 'test']
    off = {r['playlist_id']:r for r in saved['rows']['0']}
    on = {r['playlist_id']:r for r in saved['rows']['0.1']}
    assert set(off) == set(on) == {q['playlist_id'] for q in queries}
    groups = {}
    for n in ('any', 0, 1, 2, 3):
        subset = [q for q in queries if (sum(t in lyrics for t in q['seed_ids']) > 0 if n == 'any'
                                        else sum(t in lyrics for t in q['seed_ids']) == n)]
        if not subset:
            continue
        metrics = {}
        for metric in ('ndcg10', 'recall100'):
            a = [on[q['playlist_id']][metric] for q in subset]
            b = [off[q['playlist_id']][metric] for q in subset]
            metrics[metric] = dict(off=float(np.mean(b)), on=float(np.mean(a)), paired=paired(a,b))
        coverage = {}
        for key, lookup in [('off',off), ('on',on)]:
            ranked = set(t for q in subset for t in lookup[q['playlist_id']]['ranking'])
            coverage[key] = dict(unique=len(ranked), fraction=len(ranked)/saved['catalog_size'])
        groups[str(n)] = dict(queries=len(subset), metrics=metrics, coverage100=coverage,
            target_slots=sum(len(q['target_ids']) for q in subset),
            target_slots_with_lyrics=sum(t in lyrics for q in subset for t in q['target_ids']))
    result = dict(protocol='Same saved Test queries and full-catalog rankings; 0% vs 10% expanded Lyrics. Groups by seed availability. Exploratory subgroup analysis.',
                  groups=groups)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    for n,d in groups.items():
        print(n, d['queries'], {k:(v['off'],v['on']) for k,v in d['metrics'].items()},
              'targets',d['target_slots_with_lyrics'],d['target_slots'])


if __name__ == '__main__':
    main()
