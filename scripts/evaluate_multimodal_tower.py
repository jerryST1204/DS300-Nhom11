"""Controlled Two-Tower feature comparison on the complete-feature catalog."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.models.two_tower import TwoTower
from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/multimodal'
OUT = ROOT / 'reports/tower_multimodal'
VARIANTS = {'Song Text': ('emotion',), 'Audio': ('audio',),
            'Lyrics': ('lyrics',), 'Audio + Lyrics': ('audio', 'lyrics'),
            'Song Text + Audio + Lyrics': ('emotion', 'audio', 'lyrics')}

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def main():
    OUT.mkdir(exist_ok=True)
    tracks, vectors, masks = load_catalog()
    ids = json.loads((SOURCE/'subset_ids.json').read_text())
    index = {t['track_id']: i for i, t in enumerate(tracks)}
    ix = np.array([index[t] for t in ids])
    with np.load(SOURCE/'audio.npz') as f:
        assert f['ids'].tolist() == [t['track_id'] for t in tracks]
        vectors['audio'], masks['audio'] = f['audio'][ix], f['mask'][ix]
    for key in ('emotion', 'lyrics'):
        assert masks[key][ix].all()
        vectors[key] = vectors[key][ix]
    assert masks['audio'].all()
    features = {k: unit(vectors[k].astype(np.float32)) for k in ('emotion','audio','lyrics')}
    assert all(np.isfinite(v).all() for v in features.values())
    allowed = set(ids)
    lookup = {t:i for i,t in enumerate(ids)}
    splits = {}
    for split in ('val', 'test'):
        splits[split] = [(q['seed_ids'], sorted(set(q['target_ids']) & allowed))
                         for q in load_split()[2] if q['split']==split
                         and set(q['seed_ids']) <= allowed and set(q['target_ids']) & allowed]
    train = load_npz(SOURCE/'train.npz')
    assert train.shape[1] == len(ids)
    results, scores = {}, {}
    for name, keys in VARIANTS.items():
        x = unit(np.concatenate([features[k] for k in keys], axis=1))
        model = TwoTower(ids, x, np.ones(len(ids), bool), seed=42)
        losses = []
        for epoch in range(5):
            loss, _ = model.fit_epoch(train, 256, .001, .1)
            losses.append(loss)
        metrics = {}
        for split, queries in splits.items():
            vals = []
            for seeds, targets in queries:
                from recommendation.evaluator import top_100
                ranked = [r['track_id'] for r in top_100(model.recommend(seeds), seeds, lookup)]
                vals.append([ndcg_at_k(ranked, targets, 10), recall_at_k(ranked, targets, 100),
                             hit_rate_at_k(ranked, targets, 10)])
            scores[name, split] = np.array(vals)
            metrics[split] = dict(zip(('ndcg10','recall100','hit10'), np.mean(vals, axis=0).tolist()))
            metrics[split]['queries'] = len(queries)
        results[name] = dict(loss=losses, **metrics)
        print(name, metrics, flush=True)
        (OUT/'results.json').write_text(json.dumps(results, indent=2))
    winner = max(results, key=lambda n: results[n]['val']['ndcg10'])
    for name in results:
        results[name]['test_paired_ndcg_vs_text'] = paired(scores[name,'test'][:,0].tolist(), scores['Song Text','test'][:,0].tolist())
    report = dict(protocol='Same 12728 catalog, train playlists, common seeds and intersected targets. Single seed, 5 epochs, fixed hyperparameters. Test previously inspected.', validation_winner=winner, variants=results)
    (OUT/'report.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
