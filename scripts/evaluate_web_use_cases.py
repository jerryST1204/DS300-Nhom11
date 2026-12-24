"""Check web use cases and a separate weak-label mood pilot with merged Lyrics."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from assistant.engine import MusicEngine
from assistant.seeds import matches
from load_data import load_catalog
from scripts.evaluate_audio_mood import mood_experiment

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = perf_counter()
    with threadpool_limits(limits=1):
        tracks, vectors, masks = load_catalog()
        mood = mood_experiment(tracks, vectors, masks)
        del tracks, vectors, masks
        engine = MusicEngine(adaptive=True)
        cases = [
            ['Nhạc buồn rap'],
            ['Nhạc thư giãn để học bài'],
            ['Nhạc Việt sau 2020, tránh rap'],
            ['Bước Qua Nhau của Vũ.', 'Chỉ 3 bài nhạc Việt không remix', 'Cho thêm 3 bài giống vậy'],
            ['Nhạc nói về tình yêu đơn phương'],
            ['Tôi nhớ một câu hát trong bài'],
        ]
        results = []
        for turns in cases:
            session = engine.session()
            history = []
            for text in turns:
                trace = {}
                t = perf_counter()
                reply = engine.reply(session, text, trace=trace)
                ids = [r['track_id'] for r in reply['items']]
                valid = all(matches(engine.finder.rows[engine.finder.lookup[i]], reply['hard_constraints'])
                            for i in ids)
                history.append(dict(text=text, status=reply['status'], mode=reply['mode'],
                                    count=len(ids), unique=len(set(ids)) == len(ids),
                                    excluded_overlap=len(set(ids) & set(reply['excluded_ids'])),
                                    hard_constraints_valid=valid, hard=reply['hard_constraints'],
                                    soft=reply['soft_preferences'], fallback=reply.get('fallback'),
                                    elapsed_ms=round((perf_counter()-t)*1000, 1)))
            results.append(history)
    report = dict(scope='Web smoke tests and separate weak-label mood classification pilot. '
                        'The current recommender uses the 12k multimodal catalog. Mood labels originate from train playlist titles, '
                        'so pilot scores are not listener judgments or end-to-end relevance.',
                  mood_pilot=mood, web_cases=results, seconds=round(perf_counter()-start, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print('Saved', args.output, 'seconds', report['seconds'], flush=True)
    print('Mood', {k: round(v['balanced_accuracy'], 4) for k,v in mood['scores'].items()}, flush=True)
    for history in results:
        print([(r['text'], r['status'], r['count'], r['hard_constraints_valid']) for r in history], flush=True)


if __name__ == '__main__':
    main()
