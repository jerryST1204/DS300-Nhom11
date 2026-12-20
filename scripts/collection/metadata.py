"""Enrich the catalog without using playlist membership."""
import csv
import collections
import sys
import unicodedata
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from bs4 import BeautifulSoup
import requests
from collect import ROOT, WORK, get, ident, lines, write_lines


def fetch(row):
    tid = row["track_id"]
    try:
        page = get(row["page_url"].replace("://zing", "://m.zing"))
        for tag in BeautifulSoup(page.content, "html.parser").select('script[type="application/ld+json"]'):
            try:
                data = json.loads(tag.string, strict=False)
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict) or ident(data.get("url", "")) != tid:
                continue
            genre = data.get("genre") or []
            if isinstance(genre, str):
                genre = genre.split(",")
            year = str(data.get("datePublished") or "")[:4]
            if not re.fullmatch(r"[0-9]{4}", year) or not 1900 <= int(year) <= date.today().year:
                year = ""
            return dict(track_id=tid, genre=genre, year=year, date=str(date.today()))
    except requests.RequestException:
        pass
    return dict(track_id=tid, genre=[], year="", date=str(date.today()))


def apply_snapshot():
    start=time.monotonic()
    p=ROOT/'data/processed'
    tracks=list(csv.DictReader((p/'tracks.csv').open(encoding='utf8',newline='')))
    full = ROOT / 'source/song_metadata.jsonl'
    snapshot = full if full.exists() else ROOT / 'source/metadata_sample.jsonl'
    sample = {r['track_id']: r for r in lines(snapshot)}
    eligible = {r['track_id'] for r in tracks if r['url_basis'] == 'zing'}
    assert sample and sample.keys() <= eligible
    if full.exists():
        assert sample.keys() == eligible
    genres={'nhac_trinh':'Nhạc Trịnh','tru_tinh':'Nhạc Trữ Tình','cach_mang':'Nhạc Cách Mạng','rap_viet':'Rap Việt','rock_viet':'Rock Việt'}
    changed=0
    for r in tracks:
     parts=[' '.join(x.split()) for x in unicodedata.normalize('NFC',r['artist']).split(',')]
     names={}
     for name in parts:
      if name:names.setdefault(name.casefold(),name)
     r['artist_normalized']=', '.join(names.values())
     changed+=r['artist_normalized']!=r['artist']
     row=sample.get(r['track_id'],{})
     tags=list(dict.fromkeys(t.strip() for t in row.get('genre',[]) if t.strip() and t.strip()!='Việt Nam'))
     r['genre']=' | '.join(tags)
     r['genre_basis']='zing' if tags else ''
     if r['url_basis']=='local_segment':
      r['genre']=genres[r['huan_id'].split(':')[0]]
      r['genre_basis']='huan_folder'
     r['release_year']=row.get('year','')
     r['year_basis']='zing_datePublished' if r['release_year'] else ''
    byid={r['track_id']:r for r in tracks}
    for filename,rows in [('tracks.csv',tracks),('demo_tracks.csv',[byid[i] for i in json.load(open(p/'demo_90_10.json'))])]:
     with (p/filename).open('w',encoding='utf8',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(tracks[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print(changed,collections.Counter(r['genre_basis'] for r in tracks),collections.Counter(r['year_basis'] for r in tracks),time.monotonic()-start)


if __name__ == "__main__":
    if "--apply" in sys.argv:
        apply_snapshot()
        sys.exit()
    start = time.monotonic()
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        pool = [r for r in csv.DictReader(f) if r["url_basis"] == "zing"]
    source = ROOT / "source/song_metadata.jsonl"
    checkpoint = WORK / "song_metadata.jsonl"
    original = source if source.exists() else ROOT / "source/metadata_sample.jsonl"
    saved = {r["track_id"]: r for r in lines(original) + lines(checkpoint)}
    with checkpoint.open("a", encoding="utf8") as out, ThreadPoolExecutor(3) as workers:
        for attempt in range(2):
            todo = [r for r in pool if r["track_id"] not in saved or
                    not any(saved[r["track_id"]][k] for k in ("genre", "year"))]
            for row in workers.map(fetch, todo):
                saved[row["track_id"]] = row
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
    assert len(saved) == len(pool)
    write_lines(source, [saved[r["track_id"]] for r in pool])
    print(len(saved), time.monotonic()-start)
