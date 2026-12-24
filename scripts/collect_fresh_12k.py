"""Freeze a new public Zing sample and collect politely with resumable logs."""
import hashlib, html, json, re
from pathlib import Path
from scripts.collection.collect import get, parse, ident, lines
from recommendation.evaluator import ndcg_at_k, recall_at_k

OUT=Path('reports/final_12k/fresh')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'plan.json'
    if not plan.exists():
        root=get('https://zingmp3.vn/sitemaps/sitemap.xml').text
        children=re.findall(r'<loc>([^<]*playlists-official[^<]*)</loc>',root)
        urls=set()
        for child in children:
            urls.update(html.unescape(x) for x in re.findall(r'<loc>(https://zingmp3.vn/playlist/[^<]+)</loc>',get(html.unescape(child)).text))
        known={r['playlist_id'] for r in lines(Path('data/processed/playlists.jsonl'))}
        for path in Path('source').rglob('*.jsonl'):
            if path.name in ('collected.jsonl','train_extra.jsonl','playlists.jsonl','test.jsonl'):
                known.update(r['playlist_id'] for r in lines(path) if 'playlist_id' in r)
        urls=sorted((u for u in urls if ident(u) not in known),
                    key=lambda u:hashlib.sha256(('viemuse-fresh-1:'+ident(u)).encode()).hexdigest())
        plan.write_text(json.dumps(dict(urls=urls[:1500],rule='Hash order of unseen public official playlist IDs'),indent=2))
    urls=json.loads(plan.read_text())['urls']
    log=OUT/'observations.jsonl'
    done={r['requested_id'] for r in lines(log)}
    for url in urls:
        code=ident(url)
        if code in done: continue
        # Stop on access restrictions or network failure, preserving prior observations.
        row=parse(url)
        with log.open('a',encoding='utf8') as f:
            print(json.dumps(dict(requested_id=code,playlist=row),ensure_ascii=False),file=f,flush=True)
        if len(done)%100==0: print('Checked',len(done)+1,'/',len(urls),flush=True)
        done.add(code)
        if len(done)>=len(urls): break
    print('Collection complete',len(done),flush=True)

if __name__=='__main__': main()
