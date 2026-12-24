"""Create an anonymized, randomized listening study from the same 53 queries."""
import csv
import json
import random
from pathlib import Path

from threadpoolctl import threadpool_limits
import numpy as np

from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.evaluator import top_100

OUT = Path('reports/final_12k/listening_study')


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    new, old = MusicRecommender(), MusicRecommender(legacy=True)
    allowed = new.catalog
    mm = new.multimodal
    fusion = HybridRRF(new.ids, [])
    queries = [q for q in load_split()[2] if q['split'] == 'test'
               and set(q['seed_ids']) <= allowed and set(q['target_ids']) & allowed]
    rng = random.Random(42)
    rows, key = [], {}
    for n, q in enumerate(queries, 1):
        seeds = q['seed_ids']
        lists = [top_100(((t, v) for t, v in fn(seeds) if t in allowed), seeds, allowed)
                 for fn in old.lyric_sources]
        legacy = mm.mmr.rerank(fusion.fuse(lists, old.rrf_k), old.mmr_lambda)
        active = new.rank(seeds)
        ranks = [[t for t, _ in r[:10]] for r in (legacy, active)]
        qid = f'Q{n:03d}'
        key[qid] = {'V7 restricted': ranks[0], 'VieMuse 12k': ranks[1]}
        seed_titles = ' | '.join(new.metadata(t)['title'] for t in seeds)
        tracks = sorted(set(ranks[0]) | set(ranks[1]))
        rng.shuffle(tracks)
        for t in tracks:
            meta = new.metadata(t)
            rows.append([qid, seed_titles, t, meta['title'], meta['artist'], meta['zing_url'] or '', ''])
    OUT.mkdir(parents=True)
    with (OUT/'ratings.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'seed_titles', 'track_id', 'title', 'artist', 'url', 'grade'])
        writer.writerows(rows)
    (OUT/'private_key.json').write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'{len(queries)} queries, {len(rows)} unique query-track pairs')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
