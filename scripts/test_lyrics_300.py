"""Paired exploratory test using 300 distinct lyric-bearing songs from test playlists."""
import hashlib
import json
import random
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.compare_lyrics import ROOT
from load_data import load_catalog, load_split
from recommendation.evaluator import ndcg_at_k, recall_at_k, top_100
from recommendation.models.als import ImplicitALS
from recommendation.models.content_cosine import ContentCosine
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.item_knn import ItemKNN
from recommendation.models.mmr import MMR
from recommendation.models.two_tower import TwoTower
from assistant.score_relevance import paired


def main():
    out = ROOT/'reports/lyrics_comparison/test_300_songs.json'
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((ROOT/'reports/zing_only/config.json').read_text(encoding='utf8'))['settings']
    tracks, vectors, masks = load_catalog()
    ids = [r['track_id'] for r in tracks]
    index = {t:i for i,t in enumerate(ids)}
    queries = [q for q in load_split()[2] if q['split'] == 'test']
    # Deterministic playlist order; take lyric-bearing members only. A playlist
    # must contribute at least four distinct songs (three seeds and one target).
    queries.sort(key=lambda q: hashlib.sha256(('lyrics300:'+q['playlist_id']).encode()).digest())
    selected, songs = [], set()
    for q in queries:
        members = [t for t in q['seed_ids']+q['target_ids'] if masks['lyrics'][index[t]]]
        random.Random('lyrics300:'+q['playlist_id']).shuffle(members)
        limited, additions = [], set()
        for t in members:
            if t in songs or len(songs | additions) < 300:
                limited.append(t)
                if t not in songs:
                    additions.add(t)
        if len(limited) < 4 or not additions:
            continue
        songs.update(additions)
        selected.append(dict(playlist_id=q['playlist_id'], seed_ids=limited[:3],
                             excluded_ids=limited[:3], target_ids=limited[3:]))
        if len(songs) == 300:
            break
    if len(songs) != 300:
        raise ValueError(f'Only {len(songs)} unique songs available')
    warm = load_split('warm')[0]['train']
    with np.load(ROOT/'reports/zing_only/als.npz') as s:
        assert np.array_equal(s['ids'], ids)
        als = ImplicitALS.__new__(ImplicitALS)
        als.songs, als.base, als.active = s['songs'], s['base'], s['active']
    als.track_ids, als.index, als.alpha = ids, index, cfg['m2']['settings']['alpha']
    with threadpool_limits(limits=1, user_api='blas'):
        knn = ItemKNN(warm, ids)
        tower = TwoTower.load(ROOT/cfg['m4']['checkpoint'], ids, vectors['emotion'], masks['emotion'])
        mmr = MMR(ids, vectors['emotion'], masks['emotion'])
        content = ContentCosine(ids, vectors, masks)
        methods = {}
        for mode, features in [('off',['emotion','summary']), ('on',['emotion','summary','lyrics'])]:
            fn = partial(content.recommend, features=features)
            h = HybridRRF(ids, [partial(knn.recommend,k=cfg['m1']['best_k']), als.recommend, fn, tower.recommend])
            def rerank(seeds, h=h):
                return mmr.rerank(h.recommend(seeds, k=cfg['m5']['best_k']), cfg['m6']['lambda'])
            methods[mode] = dict(content=fn, rrf_mmr=rerank)
        rows = []
        for q in selected:
            row = dict(**q, metrics={})
            for mode, models in methods.items():
                row['metrics'][mode] = {}
                for name, fn in models.items():
                    ranked = [r['track_id'] for r in top_100(fn(q['seed_ids']), q['excluded_ids'], index)]
                    row['metrics'][mode][name] = dict(ndcg10=ndcg_at_k(ranked,q['target_ids'],10),
                                                     recall100=recall_at_k(ranked,q['target_ids'],100))
            rows.append(row)
    summary = {}
    for name in ('content','rrf_mmr'):
        summary[name] = {}
        for metric in ('ndcg10','recall100'):
            off = [r['metrics']['off'][name][metric] for r in rows]
            on = [r['metrics']['on'][name][metric] for r in rows]
            summary[name][metric] = dict(off=float(np.mean(off)), on=float(np.mean(on)), paired=paired(on,off))
    result = dict(unique_songs=len(songs), queries=len(rows), seed_slots=3*len(rows),
                  target_slots=sum(len(q['target_ids']) for q in selected), catalog_size=len(ids),
                  protocol='Test playlist subset; all seeds and targets have lyrics. Candidates from full catalog. Exploratory, selected subset.',
                  summary=summary, rows=rows)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
