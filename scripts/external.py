"""Audit independent Zing playlists against the frozen V6 catalog."""
import csv
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from bs4 import BeautifulSoup
from collect import ROOT, WORK, get, ident, lines, write_lines

SOURCE = ROOT / "source/external"
DATA = ROOT / "data/processed"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fetch(url):
    response = get(url)
    soup = BeautifulSoup(response.content, "html.parser")
    for tag in soup.select('script[type="application/ld+json"]'):
        data = json.loads(tag.string, strict=False)
        if data.get("@type") != "MusicPlaylist":
            continue
        ids = [ident(i["url"]) for i in data["track"]["itemListElement"]
               if "/bai-hat/" in i.get("url", "")]
        mobile = get(url.replace("://zing", "://m.zing"))
        page = BeautifulSoup(mobile.content, "html.parser")
        links = page.select('.z-album-info ul.list-song li .card-info p.title a[href*="/bai-hat/"]')
        return dict(playlist_id=ident(response.url), url=url, title=data["name"],
                    genre=data.get("genre"), track_ids=list(dict.fromkeys(ids)),
                    mobile=list(dict.fromkeys(ident(a["href"]) for a in links)),
                    date=str(date.today()))
    raise ValueError(url)


def main(refresh):
    plan = read(SOURCE / "plan.json")
    baseline = set(read(SOURCE / "baseline.json"))
    rows = lines(SOURCE / "observations.jsonl")
    assert sorted(r["url"] for r in rows) == sorted(plan["urls"])
    if refresh:
        sitemap = get("https://zingmp3.vn/sitemaps/sitemap.xml").text
        pages = re.findall(r"<loc>([^<]*playlists-official[^<]*)</loc>", sitemap)
        if not pages:
            raise ValueError("No official sitemap")
        seen = baseline | {ident(r["url"]) for r in rows}
        with ThreadPoolExecutor(3) as pool:
            urls = sorted({u for page in pool.map(get, pages)
                           for u in re.findall(r"<loc>(https://zingmp3.vn/playlist/[^<]+)</loc>", page.text)
                           if ident(u) not in seen})
            (WORK / "external_plan.json").write_text(json.dumps(dict(plan, urls=urls)), encoding="utf8")
            extra = list(pool.map(fetch, urls))
        write_lines(WORK / "external_new.jsonl", extra)
        rows.extend(extra)
    catalog = set(read(DATA / "track_ids.json"))
    with (DATA / "aliases.csv").open(encoding="utf8", newline="") as f:
        aliases = {r["original_id"]: r["canonical_id"] for r in csv.DictReader(f)}
    old = lines(DATA / "playlists.jsonl")
    blocked = baseline | {r["playlist_id"] for r in old}
    for name in ("collected.jsonl", "train_extra.jsonl", "holdout/test.jsonl"):
        blocked.update(r["playlist_id"] for r in lines(ROOT / "source" / name))
    sets = [set(r["track_ids"]) for r in old]
    queries, audit = [], []
    for r in rows:
        pid = r["playlist_id"]
        desktop, mobile = set(r["track_ids"]), set(r["mobile"])
        # Only use mobile additions if both pages agree on most desktop tracks.
        songs = desktop | mobile if desktop and len(desktop & mobile) >= .7 * len(desktop) else desktop
        mapped = {aliases.get(t, t) for t in songs} & catalog
        similarity = max((len(mapped & s) / len(mapped | s) for s in sets), default=0)
        if pid in blocked or ident(r["url"]) in blocked:
            status = "known_id"
        elif len(mapped) < plan["min_mapped"]:
            status = "too_few"
        elif similarity >= plan["jaccard"]:
            status = "near_duplicate"
        else:
            status = "accepted"
            ids = sorted(mapped)
            random.Random(plan["seed"] + ":" + pid).shuffle(ids)
            n = plan["seeds"]
            assert n == 3 and len(ids) > n and not set(ids[:n]) & set(ids[n:])
            queries.append(dict(playlist_id=pid, seed_ids=ids[:n], excluded_ids=ids[:n],
                                target_ids=ids[n:], task="main", split="external"))
            sets.append(mapped)
            blocked.add(pid)
        audit.append(dict(playlist_id=pid, title=r["title"], mapped=len(mapped),
                          max_jaccard=similarity, status=status))
    write_lines(WORK / "external_queries.jsonl", queries)
    write_lines(WORK / "external_audit.jsonl", audit)
    print(Counter(r["status"] for r in audit), Counter(r["mapped"] for r in audit))


if __name__ == "__main__":
    main("--refresh" in sys.argv)
