"""Replay existing external playlist proxies against the Zing-only model."""
import json
from pathlib import Path

from threadpoolctl import threadpool_limits
from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.engine import MusicEngine
from assistant.catalog_retrieval import diversify_artists
from assistant.nlu import words
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/zing_only'


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    if args.output != OUT and args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api='blas'):
        engine = MusicEngine()
        for name, source in [('nhaccuatui', 'nct_holdout_v3'), ('apple', 'apple_holdout')]:
            queries = json.loads((ROOT / 'source' / source / 'queries.json').read_text(encoding='utf8'))
            rows = []
            excluded_seeds = excluded_targets = 0
            for q in queries:
                if not set(q['seeds']) <= engine.model.catalog:
                    excluded_seeds += 1
                    continue
                targets = set(q['targets']) & engine.model.catalog
                excluded_targets += len(set(q['targets']) - targets)
                if not targets:
                    continue
                state = dict(status='ready', seed_ids=q['seeds'], excluded_ids=q['seeds'],
                             hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=10)
                _, pool = engine.retrieve(state)
                pool = pool[:20]
                diverse = diversify_artists(pool, engine.finder, state, 10)
                ranks = {'RRF+MMR': [r['track_id'] for r in pool],
                         'Conversational filtering': [r['track_id'] for r in diverse]}
                metrics = {}
                for method, ids in ranks.items():
                    artists = {words(engine.finder.rows[engine.finder.lookup[t]]['artist'].split(', ')[0]) for t in ids[:10]}
                    metrics[method] = dict(ndcg10=ndcg_at_k(ids, targets, 10),
                        recall10=recall_at_k(ids, targets, 10), hit10=hit_rate_at_k(ids, targets, 10),
                        unique_artists=len(artists))
                rows.append(dict(id=q['id'], targets=sorted(targets), rankings=ranks, metrics=metrics))
            summary = {method: {key: sum(r['metrics'][method][key] for r in rows) / len(rows)
                       for key in rows[0]['metrics'][method]} for method in ranks}
            result = dict(source=source, queries=len(rows), original_queries=len(queries),
                          skipped_missing_seeds=excluded_seeds, removed_targets=excluded_targets,
                          summary=summary, rows=rows)
            result['paired_filter_minus_base'] = {key: paired(
                [r['metrics']['Conversational filtering'][key] for r in rows],
                [r['metrics']['RRF+MMR'][key] for r in rows]) for key in summary['RRF+MMR']}
            (args.output / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
            print(name, len(rows), summary, flush=True)


if __name__ == '__main__':
    main()
