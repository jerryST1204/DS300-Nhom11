"""Freeze and collect a cross-platform holdout from public NhacCuaTui pages."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from assistant.nlu import words

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "source/nct_holdout_v2"
BASE = "https://www.nhaccuatui.com"
GENRES = ("nhac-tre-moi", "tru-tinh-moi", "rap-viet-moi", "nhac-trinh-moi",
          "rock-viet-moi", "pop-moi", "tien-chien-moi", "rbhip-hoprap-moi")
SEED = "ds300-nct-holdout-1"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class PublicPages:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "DS300Research/1.0 (academic public playlist study)"
        response = self.session.get(BASE + "/robots.txt", timeout=25)
        response.raise_for_status()
        self.robots = RobotFileParser()
        self.robots.parse(response.text.splitlines())
        self.last = 0

    def get(self, url):
        for _ in range(5):
            if urlparse(url).netloc != "www.nhaccuatui.com" or not self.robots.can_fetch("*", url):
                raise ValueError("URL outside permitted public pages")
            time.sleep(max(0, .5 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            r = self.session.get(url, timeout=30, allow_redirects=False)
            if r.status_code in (301, 302, 307, 308):
                from urllib.parse import urljoin
                url = urljoin(url, r.headers["Location"])
                continue
            r.raise_for_status()
            return BeautifulSoup(r.content, "html.parser"), url
        raise ValueError("Too many redirects")


def ld(soup, kind):
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            row = json.loads(tag.get_text())
        except (ValueError, TypeError):
            continue
        if isinstance(row, dict) and row.get("@type") == kind:
            return row
    return {}


def plan():
    OUT.mkdir(exist_ok=True)
    dest = OUT / "plan.json"
    if dest.exists():
        raise FileExistsError(dest)
    web, urls = PublicPages(), {}
    for genre in GENRES:
        found = set()
        for page in ("",):
            soup, _ = web.get(f"{BASE}/playlist/{genre}{page}.html")
            for a in soup.select("a[href]"):
                match = re.search(r"/playlist/[^/]+\.([A-Za-z0-9]+)\.html$", a["href"])
                if match:
                    found.add(match[1])
        ordered = sorted(found, key=lambda x: hashlib.sha256(f"{SEED}:{genre}:{x}".encode()).digest())
        for code in ordered[:20]:
            urls.setdefault(code, genre)
    rows = [dict(id=code, genre=genre, url=f"{BASE}/playlist/{code}") for code, genre in sorted(urls.items())]
    if not rows:
        raise ValueError("No playlist URLs discovered")
    with dest.open("x", encoding="utf8") as f:
        json.dump(dict(seed=SEED, date=str(date.today()), rule="20 hashed IDs per category from public first page", urls=rows),
                  f, ensure_ascii=False, indent=2)
    print("Frozen", len(rows), "URLs", flush=True)


def collect():
    plan_rows = read(OUT / "plan.json")["urls"]
    catalog = defaultdict(list)
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            catalog[words(r["title"])].append(r)
    web = PublicPages()
    songs = {r["url"]: r for r in lines(OUT / "songs.jsonl")}
    done = {r["id"] for r in lines(OUT / "playlists.jsonl")}
    for p in plan_rows:
        if p["id"] in done:
            continue
        try:
            soup, url = web.get(p["url"])
            data = ld(soup, "MusicPlaylist")
            mapped, raw = [], []
            for item in data.get("track", []):
                title, link = item.get("name", ""), item.get("url", "").split("?")[0]
                candidates = catalog.get(words(title), [])
                raw.append(dict(title=title, url=link))
                if not candidates or not re.fullmatch(re.escape(BASE) + r"/song/[A-Za-z0-9]+", link):
                    continue
                if link not in songs:
                    song_soup, _ = web.get(link)
                    song = ld(song_soup, "MusicRecording")
                    record = dict(url=link, title=song.get("name", ""),
                                  artists=[a.get("name", "") for a in song.get("byArtist", [])])
                    append(OUT / "songs.jsonl", record)
                    songs[link] = record
                record = songs[link]
                artists = {words(a) for a in record["artists"] if a}
                matches = [r["track_id"] for r in candidates if words(record["title"]) == words(title)
                           and artists and artists == {words(a) for a in r["artist"].split(", ") if a}]
                if len(matches) == 1:
                    mapped.append(matches[0])
            result = dict(**p, title=data.get("name", ""), raw=raw, mapped=list(dict.fromkeys(mapped)),
                          date=str(date.today()), error=None)
        except (requests.RequestException, ValueError, KeyError) as exc:
            print("Retry later", p["id"], type(exc).__name__, flush=True)
            raise
        append(OUT / "playlists.jsonl", result)
        print(len(done)+1, "/", len(plan_rows), p["id"], len(result["mapped"]), flush=True)
        done.add(p["id"])


def freeze():
    rows = lines(OUT / "playlists.jsonl")
    assert len(rows) == len(read(OUT / "plan.json")["urls"])
    previous = lines(ROOT / "data/processed/playlists.jsonl")
    sets = [set(r["track_ids"]) for r in previous]
    queries, audit = [], []
    for r in rows:
        ids = set(r["mapped"])
        similarity = max((len(ids & s) / len(ids | s) for s in sets), default=0)
        status = "too_few" if len(ids) < 4 else "near_duplicate" if similarity >= .9 else "accepted"
        audit.append(dict(id=r["id"], mapped=len(ids), max_jaccard=similarity, status=status))
        if status == "accepted":
            ordered = sorted(ids)
            random.Random(f"{SEED}:{r['id']}").shuffle(ordered)
            queries.append(dict(id=r["id"], seeds=ordered[:3], targets=ordered[3:], url=r["url"]))
            sets.append(ids)
    for name, data in (("audit.json", audit), ("queries.json", queries)):
        with (OUT / name).open("x", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print("Accepted", len(queries), "/", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "collect", "freeze"))
    a = p.parse_args()
    {"plan": plan, "collect": collect, "freeze": freeze}[a.action]()
