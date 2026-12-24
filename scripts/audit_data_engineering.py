"""Read-only data integrity and coverage audit. Run from the repository root."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from load_data import load_catalog, load_split


def main():
    tracks, vectors, masks = load_catalog()
    splits, playlists, queries = load_split()
    train = splits['train'].getnnz(axis=0)
    result = dict(catalog=len(tracks), vectors={}, metadata={}, splits={},
                  audio_lyrics=int((masks['audio'] & masks['lyrics']).sum()))
    for name, values in vectors.items():
        x = np.asarray(values)
        norms = np.linalg.norm(x, axis=1)
        present = masks[name]
        result['vectors'][name] = dict(shape=list(x.shape), present=int(present.sum()),
            nonfinite=int((~np.isfinite(x)).sum()),
            present_zero=int((present & (norms == 0)).sum()),
            absent_nonzero=int((~present & (norms > 0)).sum()))
    for key in ('source','language','language_basis','genre_basis','year_basis','duration_basis','url_basis'):
        result['metadata'][key] = dict(Counter(r[key] for r in tracks))
    result['missing'] = {k:sum(not r[k].strip() for r in tracks)
                         for k in ('title','artist','page_url','genre','release_year','duration')}
    groups = defaultdict(list)
    for r in tracks:
        groups[(r['title'].strip().casefold(), r['artist'].strip().casefold())].append(r['track_id'])
    result['same_title_artist'] = dict(groups=sum(len(g)>1 for g in groups.values()),
        tracks=sum(len(g) for g in groups.values() if len(g)>1))
    for k in (0,'warm',2,3,5):
        s, p, q = load_split(k)
        sets = {name:set(ids) for name,ids in p.items()}
        result['splits'][str(k)] = dict(playlists={n:x.shape[0] for n,x in s.items()},
            interactions={n:x.nnz for n,x in s.items()}, queries=len(q),
            overlap={a+'_'+b:len(sets[a]&sets[b]) for a,b in
                     [('train','val'),('train','test'),('val','test')]})
    result['train_singletons'] = int((train == 1).sum())
    result['test_cold_interactions'] = int(splits['test'][:,train == 0].sum())
    for a,b in [('val','train'),('test','train'),('test','val')]:
        x,y = splits[a], splits[b]
        overlap = (x @ y.T).tocoo()
        j = overlap.data / (x.getnnz(1)[overlap.row]+y.getnnz(1)[overlap.col]-overlap.data)
        result.setdefault('playlist_jaccard', {})[a+'_'+b] = dict(
            max=float(j.max()) if len(j) else 0., pairs_at_least_09=int((j>=.9).sum()))
    out = Path('reports/data_audit/current.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
