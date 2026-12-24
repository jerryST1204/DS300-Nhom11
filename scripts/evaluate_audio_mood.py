"""Evaluate audio-aware Content Cosine and a separate weak-label mood pilot."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from load_data import BASE, load_catalog, load_split, load_audio, song_index
from recommendation.evaluator import ndcg_at_k, recall_at_k
from recommendation.models.content_cosine import ContentCosine

ROOT = BASE.parent
OUT = ROOT / 'reports/audio_mood_experiments'
WEIGHTS = (0.0, 0.1, 0.2, 0.3)


def audio_recommendation(tracks, vectors, masks):
    ids = [t['track_id'] for t in tracks]
    index = {t: i for i, t in enumerate(ids)}
    content = ContentCosine(ids, vectors, masks)
    queries = load_split()[2]

    def run(split, weights):
        rows = {w: [] for w in weights}
        covered = {w: set() for w in weights}
        audio_seed_queries = 0
        for q in (q for q in queries if q['split'] == split):
            seeds = np.array([index[t] for t in q['seed_ids']], dtype=int)
            excluded = {index[t] for t in q['excluded_ids']}
            targets = q['target_ids']
            scores = {}
            for name, (values, valid) in content.features.items():
                available = seeds[valid[seeds]]
                if len(available):
                    scores[name] = (values @ values[available].mean(axis=0), valid)
            audio_seed_queries += int('audio' in scores)
            for w in weights:
                total = np.zeros(len(ids), dtype=np.float64)
                denom = np.zeros(len(ids), dtype=np.float64)
                for name, weight in [('emotion', .45*(1-w)), ('summary', .45*(1-w)),
                                     ('lyrics', .1*(1-w)), ('audio', w)]:
                    if not weight or name not in scores:
                        continue
                    s, valid = scores[name]
                    total[valid] += weight * s[valid]
                    denom[valid] += weight
                active = np.flatnonzero(denom > 0)
                total[active] /= denom[active]
                order = active[np.argsort(-total[active], kind='stable')]
                ranking = [ids[i] for i in order if i not in excluded][:100]
                covered[w].update(ranking)
                rows[w].append({'ndcg@10': ndcg_at_k(ranking, targets, 10),
                                'recall@100': recall_at_k(ranking, targets, 100),
                                'has_audio_seed': bool('audio' in scores)})
        result = {}
        rng = np.random.default_rng(42)
        sample = rng.integers(0, len(rows[0.0]), size=(2000, len(rows[0.0])))
        for w in weights:
            summary = {k: float(np.mean([r[k] for r in rows[w]])) for k in ('ndcg@10', 'recall@100')}
            differences = {}
            for k in summary:
                delta = np.array([r[k] for r in rows[w]]) - np.array([r[k] for r in rows[0.0]])
                differences[k] = {'mean': float(delta.mean()),
                                  'paired_bootstrap_95ci': np.quantile(delta[sample].mean(axis=1), [.025, .975]).tolist()}
            audio_rows = [r for r in rows[w] if r['has_audio_seed']]
            result[str(w)] = {'queries': len(rows[w]), 'audio_seed_queries': audio_seed_queries,
                              **summary, 'catalog_coverage@100': len(covered[w])/len(ids),
                              'audio_seed_only': {k: float(np.mean([r[k] for r in audio_rows])) for k in summary},
                              'minus_baseline': differences}
        return result

    validation = run('val', WEIGHTS)
    best = max(WEIGHTS, key=lambda w: (validation[str(w)]['ndcg@10'],
                                        validation[str(w)]['recall@100'], -w))
    best_nonzero = max(WEIGHTS[1:], key=lambda w: (validation[str(w)]['ndcg@10'],
                                                 validation[str(w)]['recall@100'], -w))
    test = run('test', tuple(sorted({0.0, best, best_nonzero})))
    return {'protocol': 'Full catalog; validation selects audio weight by NDCG@10, then Recall@100. '
                        'Existing 0.45/0.45/0.10 weights scaled by (1-audio_weight); '
                        'missing modalities renormalized per candidate. Test is historically reused.',
            'validation': validation, 'selected_audio_weight': best,
            'best_nonzero_on_validation': best_nonzero, 'test': test}


def mood_experiment(tracks, vectors, masks):
    index = {t['track_id']: i for i, t in enumerate(tracks)}
    with (ROOT / 'reports/review/mood_pilot.csv').open(encoding='utf-8-sig', newline='') as f:
        all_rows = [r for r in csv.DictReader(f) if r['track_id'] in index]
    both = [r for r in all_rows if masks['audio'][index[r['track_id']]]
            and masks['lyrics'][index[r['track_id']]]]
    labels = sorted({r['weak_mood'] for r in both})
    counts = dict(Counter(r['weak_mood'] for r in both))
    # Only two classes have enough examples and independent playlist sources.
    classes = ['buồn', 'thư giãn']
    rows = [r for r in both if r['weak_mood'] in classes]
    ix = np.array([index[r['track_id']] for r in rows])
    y = np.array([r['weak_mood'] for r in rows])
    playlists = [set(filter(None, r['train_playlist_ids'].split('|'))) for r in rows]
    artists = [set(filter(None, re.split(r'\s*(?:,|&|;| feat\. | ft\. )\s*',
                                        tracks[i]['artist'].casefold()))) for i in ix]
    groups = np.array([sorted(p)[0] for p in playlists])
    raw_audio, raw_mask = load_audio(ROOT / 'source/audio.csv', song_index(tracks), len(tracks))
    assert raw_mask[ix].all()
    lyrics = normalize(np.asarray(vectors['lyrics'][ix], dtype=np.float64))
    predictions = {name: np.empty(len(rows), dtype=y.dtype) for name in ('audio', 'lyrics', 'fusion', 'majority')}
    folds = []
    for train, test in StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(ix, y, groups):
        held_playlists = set().union(*(playlists[i] for i in test))
        held_artists = set().union(*(artists[i] for i in test))
        train = np.array([i for i in train if playlists[i].isdisjoint(held_playlists)
                          and artists[i].isdisjoint(held_artists)], dtype=int)
        if len(set(y[train])) != 2 or len(set(y[test])) != 2:
            raise ValueError('Insufficient independent groups for binary mood evaluation')
        scaler = StandardScaler().fit(raw_audio[ix[train]])
        audio = normalize(scaler.transform(raw_audio[ix]))
        features = {'audio': audio, 'lyrics': lyrics,
                    'fusion': np.concatenate([audio, lyrics], axis=1) / np.sqrt(2)}
        for name, x in features.items():
            model = LogisticRegression(class_weight='balanced', C=1, max_iter=1000, random_state=42)
            model.fit(x[train], y[train])
            predictions[name][test] = model.predict(x[test])
        predictions['majority'][test] = Counter(y[train]).most_common(1)[0][0]
        folds.append({'train': len(train), 'test': len(test), 'train_classes': dict(Counter(y[train])),
                      'test_classes': dict(Counter(y[test]))})
    scores = {}
    for name, pred in predictions.items():
        scores[name] = {'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                        'macro_f1': float(f1_score(y, pred, labels=classes, average='macro', zero_division=0)),
                        'confusion_matrix': confusion_matrix(y, pred, labels=classes).tolist()}
    return {'label_source': 'Weak labels from train playlist titles, not listener ratings.',
            'all_labeled': len(all_rows), 'both_modalities': len(both), 'both_class_counts': counts,
            'evaluated_classes': classes, 'evaluated': len(rows), 'folds': folds, 'scores': scores,
            'protocol': 'Three stratified playlist-group folds, purging shared playlist and credited artists '
                        'from training. Audio scaler fit on training only. Binary pilot; rare classes excluded. '
                        'Lyrics embeddings and audio compared on identical tracks and folds.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with threadpool_limits(limits=1):
        tracks, vectors, masks = load_catalog()
        print('Loaded catalog', len(tracks), flush=True)
        recommendation = audio_recommendation(tracks, vectors, masks)
        print('Recommendation evaluation complete', flush=True)
        mood = mood_experiment(tracks, vectors, masks)
    for name, result in [('content_audio', recommendation), ('mood', mood)]:
        (args.output / (name + '.json')).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('Saved', args.output, 'seconds', round(perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    main()
