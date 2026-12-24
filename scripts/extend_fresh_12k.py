"""Collect a fixed second batch for sample size only, without tuning models."""
import hashlib
import html
import json
import re
from pathlib import Path

from scripts.collection.collect import get, parse, ident

ROOT = Path('reports/final_12k/fresh')


def main():
    first = json.loads((ROOT/'plan.json').read_text(encoding='utf8'))['urls']
    plan = ROOT/'extension_plan.json'
    if not plan.exists():
        root = get('https://zingmp3.vn/sitemaps/sitemap.xml').text
        children = re.findall(r'<loc>([^<]*playlists-official[^<]*)</loc>', root)
        urls = set()
        for child in children:
            urls.update(html.unescape(x) for x in re.findall(
                r'<loc>(https://zingmp3.vn/playlist/[^<]+)</loc>', get(html.unescape(child)).text))
        from scripts.collection.collect import lines
        known = {r['playlist_id'] for r in lines(Path('data/processed/playlists.jsonl'))}
        for p in Path('source').rglob('*.jsonl'):
            if p.name in ('collected.jsonl','train_extra.jsonl','playlists.jsonl','test.jsonl'):
                known.update(r['playlist_id'] for r in lines(p) if 'playlist_id' in r)
        ordered = sorted((u for u in urls if ident(u) not in known), key=lambda u:
                         hashlib.sha256(('viemuse-fresh-1:'+ident(u)).encode()).hexdigest())
        if ordered[:len(first)] != first:
            raise RuntimeError('Sitemap changed; inspect before extending the frozen sample')
        plan.write_text(json.dumps(dict(urls=ordered[len(first):len(first)+1000],
            rule='Next 1000 hash-ordered URLs, added for sample size after first batch; no tuning'), indent=2), encoding='utf8')
    urls = json.loads(plan.read_text(encoding='utf8'))['urls']
    log = ROOT/'extension_observations.jsonl'
    from scripts.collection.collect import lines
    done = {r['requested_id'] for r in lines(log)}
    for url in urls:
        code = ident(url)
        if code in done:
            continue
        row = parse(url)
        with log.open('a', encoding='utf8') as f:
            print(json.dumps(dict(requested_id=code, playlist=row), ensure_ascii=False), file=f, flush=True)
        done.add(code)
        if len(done) % 100 == 0:
            print('Extension checked', len(done), '/', len(urls), flush=True)
    print('Extension complete', len(done), flush=True)


if __name__ == '__main__':
    main()
