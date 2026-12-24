"""Compare training catalogs on identical seeds, targets and candidates."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from load_data import load_split
from recommendation.recommender import MusicRecommender
from recommendation.multimodal import Multimodal, OUT
from recommendation.models.hybrid_rrf import HybridRRF
from recommendation.models.mmr import MMR
from scripts.tune_multimodal import measure, save
from assistant.score_relevance import paired
from recommendation.evaluator import ndcg_at_k, recall_at_k

def main():
    model = MusicRecommender(legacy=True)
    narrow = Multimodal(model, True)
    broad = Multimodal(model)
    broad.allowed, broad.ids, broad.ix = narrow.allowed, narrow.ids, narrow.ix
    broad.local = broad.full
    broad.fusion = HybridRRF(broad.ids, [])
    broad.mmr = MMR(broad.ids, broad.features['emotion'][0][broad.ix], np.ones(len(broad.ids), bool))
    original = [q for q in load_split()[2] if q['split'] == 'test']
    queries = [dict(q, target_ids=sorted(set(q['target_ids']) & narrow.allowed))
               for q in original if set(q['seed_ids']) <= narrow.allowed
               and set(q['target_ids']) & narrow.allowed]
    plans = json.loads((OUT/'locked.json').read_text())['plans']
    results, scores = {}, {}
    for name, m, cfg in [('full_training', broad, plans['full']),
                         ('subset_training', narrow, plans['full']),
                         ('subset_own_config', narrow, plans['subset'])]:
        rows = []
        for q in queries:
            ranked = [t for t, _ in m.rank(q['seed_ids'], cfg)]
            assert set(ranked) <= narrow.allowed and not set(ranked) & set(q['seed_ids'])
            rows.append((q, ranked))
        results[name] = measure(m, rows)
        results[name]['coverage_within_subset'] = results[name]['unique'] / len(narrow.ids)
        scores[name] = [[fn(r, q['target_ids'], k) for q, r in rows]
                        for fn, k in [(ndcg_at_k, 10), (recall_at_k, 100)]]
        if name != 'full_training':
            results[name]['paired_vs_full_training'] = [
                paired(v, b) for v, b in zip(scores[name], scores['full_training'])]
    save('common_catalog.json', dict(protocol='Same seeds, targets intersected with 12728, same candidate catalog. First two use full validation configuration. Test reused for diagnosis.', queries=len(queries), results=results))
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
