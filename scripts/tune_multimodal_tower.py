"""Select feature weights on validation across fixed training seeds."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from load_data import load_catalog, load_split
from recommendation.models.two_tower import TwoTower
from recommendation.evaluator import top_100, ndcg_at_k, recall_at_k, hit_rate_at_k
from assistant.score_relevance import paired
from scripts.evaluate_multimodal_tower import unit, SOURCE

OUT = SOURCE.parent / 'tower_weight_search'
SEEDS = (42, 123, 2026)
# Weights correspond to squared norms of the three normalized feature blocks.
WEIGHTS = ((1., 0., 0.), (.8, .1, .1), (.6, .2, .2), (.4, .3, .3),
           (.6, .3, .1), (.6, .1, .3), (0., .5, .5))

def main():
    OUT.mkdir(exist_ok=True)
    tracks, vectors, masks = load_catalog()
    ids = json.loads((SOURCE/'subset_ids.json').read_text())
    index = {t['track_id']:i for i,t in enumerate(tracks)}
    ix = np.array([index[t] for t in ids])
    with np.load(SOURCE/'audio.npz') as f:
        assert f['ids'].tolist() == [t['track_id'] for t in tracks]
        audio = f['audio'][ix]
        assert f['mask'][ix].all()
    assert masks['emotion'][ix].all() and masks['lyrics'][ix].all()
    blocks = [unit(np.asarray(vectors['emotion'][ix], dtype=np.float32)),
              unit(np.asarray(audio, dtype=np.float32)),
              unit(np.asarray(vectors['lyrics'][ix], dtype=np.float32))]
    assert all(np.isfinite(x).all() for x in blocks)
    allowed = set(ids)
    lookup = {t:i for i,t in enumerate(ids)}
    queries = load_split()[2]
    def split_queries(split):
        return [(q['seed_ids'], sorted(set(q['target_ids']) & allowed))
                for q in queries if q['split']==split and set(q['seed_ids']) <= allowed
                and set(q['target_ids']) & allowed]
    val = split_queries('val')
    train = load_npz(SOURCE/'train.npz')
    assert train.shape[1] == len(ids)
    def features(weights):
        return np.concatenate([x*np.sqrt(w) for x,w in zip(blocks,weights) if w],axis=1).astype(np.float32)
    def evaluate(model, qs):
        rows = []
        for seeds, targets in qs:
            ranked = [r['track_id'] for r in top_100(model.recommend(seeds), seeds, lookup)]
            rows.append([ndcg_at_k(ranked, targets, 10), recall_at_k(ranked, targets, 100),
                         hit_rate_at_k(ranked, targets, 10)])
        return np.array(rows)
    def summarize(rows):
        return dict(zip(('ndcg10','recall100','hit10'),rows.mean(axis=0).tolist()))
    trials, checkpoints, val_scores = [], {}, {}
    for weights in WEIGHTS:
        x = features(weights)
        for seed in SEEDS:
            model = TwoTower(ids, x, np.ones(len(ids), bool), seed=seed)
            losses = [model.fit_epoch(train, 256, .001, .1)[0] for _ in range(5)]
            scores = evaluate(model,val)
            checkpoints[weights,seed] = model.weights.copy()
            val_scores[weights,seed] = scores
            trials.append(dict(weights=weights, seed=seed, loss=losses, val=summarize(scores)))
        print('Validation',weights,flush=True)
        (OUT/'validation.json').write_text(json.dumps(trials,indent=2))
    aggregate = []
    for w in WEIGHTS:
        a = np.array([val_scores[w,s].mean(axis=0) for s in SEEDS])
        aggregate.append(dict(weights=w, mean=summarize(a), ndcg10_sd=float(a[:,0].std(ddof=1))))
    winner = max(WEIGHTS,key=lambda w:np.mean([val_scores[w,s][:,0].mean() for s in SEEDS]))
    locked = dict(winner=winner, selection='Mean validation NDCG@10 across three seeds',
                  seeds=SEEDS, epochs=5, validation=aggregate)
    (OUT/'locked.json').write_text(json.dumps(locked,indent=2))
    # Test only the locked winner and the baseline after selection.
    test = split_queries('test')
    baseline = WEIGHTS[0]
    test_scores = {}
    for w in dict.fromkeys((baseline,winner)):
        x = features(w)
        for seed in SEEDS:
            model = TwoTower(ids,x,np.ones(len(ids),bool),seed=seed)
            model.weights = checkpoints[w,seed]
            model.prepare_items()
            test_scores[w,seed] = evaluate(model,test)
    a = np.stack([test_scores[winner,s] for s in SEEDS])
    b = np.stack([test_scores[baseline,s] for s in SEEDS])
    report = dict(**locked, test_queries=len(test), test_baseline=summarize(b.reshape(-1,3)),
                  test_winner=summarize(a.reshape(-1,3)),
                  test_by_seed=[dict(seed=s, baseline=summarize(b[i]),winner=summarize(a[i])) for i,s in enumerate(SEEDS)],
                  paired_ndcg=paired(a[:,:,0].mean(axis=0),b[:,:,0].mean(axis=0)),
                  limitation='Test previously inspected. Bootstrap over queries after averaging seeds. Three seeds and fixed training hyperparameters.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
