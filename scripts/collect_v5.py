"""Thu playlist Zing công khai cho thí nghiệm V5."""
import argparse
import collections
import csv
import hashlib
import html
import json
import random
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work_v5"
WORK.mkdir(exist_ok=True)
LOCK = threading.Lock()
LAST = [0.0]
STOP = threading.Event()
RULES = {}


def get(url):
    host = urlparse(url).netloc
    if host not in ("zingmp3.vn", "m.zingmp3.vn"):
        raise ValueError("Unexpected host")
    with LOCK:
        if STOP.is_set():
            raise RuntimeError("Collection stopped")
        if host not in RULES:
            response = requests.get(f"https://{host}/robots.txt", timeout=20)
            response.raise_for_status()
            rule = RobotFileParser()
            rule.parse(response.text.splitlines())
            RULES[host] = rule
        if not RULES[host].can_fetch("*", url):
            raise PermissionError("Disallowed by robots.txt")
        time.sleep(max(0, 0.4 - (time.monotonic() - LAST[0])))
        LAST[0] = time.monotonic()
    response = requests.get(url, timeout=25)
    if response.status_code in (403, 429):
        STOP.set()
        raise RuntimeError(f"Site returned {response.status_code}; stopping")
    response.raise_for_status()
    return response


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []


def write_lines(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def slug(text):
    s = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return re.sub("[^a-z0-9]+", "-", s.encode("ascii", "ignore").decode()).strip("-")


def ident(url):
    return Path(urlparse(url).path).stem


def discover():
    path = WORK / "plan.json"
    if path.exists():
        raise RuntimeError("A frozen plan already exists")
    cache = WORK / "sitemap_urls.json"
    if cache.exists():
        urls = set(json.loads(cache.read_text(encoding="utf8")))
    else:
        sitemap = get("https://zingmp3.vn/sitemaps/sitemap.xml").text
        children = re.findall(r"<loc>([^<]*playlists-official[^<]*)</loc>", sitemap)
        urls = set()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for response in pool.map(get, children):
                urls.update(html.unescape(x) for x in re.findall(
                    r"<loc>(https://zingmp3.vn/playlist/[^<]+)</loc>", response.text))
        cache.write_text(json.dumps(sorted(urls)), encoding="utf8")
    old = {x["playlist_id"] for x in lines(ROOT / "data/processed/playlists.jsonl")}
    old.update(x["playlist_id"] for x in lines(ROOT / "source/collected.jsonl"))
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = {r["track_id"]: r for r in csv.DictReader(f)}
    from scipy.sparse import load_npz
    support = load_npz(ROOT / "data/splits/full/train.npz").getnnz(axis=0)
    artists = collections.Counter()
    for row in tracks.values():
        if support[int(row["song_id"])] <= 1:
            artists.update(slug(a) for a in row["artist"].split(", "))
    train = []
    for url in urls:
        name = slug(url.split("/")[-2])
        artist = name.split("nhat-cua-")[-1] if "nhat-cua-" in name else ""
        if ident(url) not in old and artist and artists[artist]:
            train.append((artists[artist], url))
    train.sort(key=lambda x: (-x[0], x[1]))
    train_urls = [u for _, u in train[:1500]]
    reserved = {ident(u) for u in train_urls}
    test = [u for u in urls if ident(u) not in old and ident(u) not in reserved]
    test.sort(key=lambda u: hashlib.sha256(("ds300-independent-2027:" + ident(u)).encode()).hexdigest())
    plan = dict(created=str(date.today()), seed="ds300-independent-2027",
                test_urls=test[:1000], train_urls=train_urls,
                test_rule="Hash sample of unobserved sitemap IDs",
                train_rule="Artist match to tracks with <=1 train occurrence")
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf8")
    print("Plan frozen", len(plan["test_urls"]), "test URLs,", len(train_urls), "train URLs", flush=True)


def parse(url):
    response = get(url)
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(response.content, "html.parser")
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(tag.string, strict=False)
        except (ValueError, TypeError):
            continue
        if not isinstance(data, dict) or data.get("@type") != "MusicPlaylist" or "track" not in data:
            continue
        if not any(x in str(data.get("genre", "")) for x in ("Việt Nam", "V-Pop")):
            return None
        tracks = {}
        for item in data["track"].get("itemListElement", []):
            link = item.get("url", "").split("#")[0]
            if "/bai-hat/" in link:
                tracks[ident(link)] = link
        if len(tracks) < 5:
            return None
        # Mobile public page sometimes contains more tracks.
        if len(tracks) >= 19:
            mobile = get(url.replace("zingmp3.vn", "m.zingmp3.vn"))
            ms = BeautifulSoup(mobile.content, "html.parser")
            extra = {}
            for a in ms.select(".z-album-info ul.list-song li .card-info p.title a[href*='/bai-hat/']"):
                link = a["href"].split("#")[0].replace("m.zingmp3.vn", "zingmp3.vn")
                if link.startswith("/"):
                    link = "https://zingmp3.vn" + link
                if link.startswith("https://zingmp3.vn/bai-hat/"):
                    extra[ident(link)] = link
            shared = len(set(tracks) & set(extra))
            if shared >= max(3, len(tracks) * .7):
                tracks.update(extra)
        return {"playlist_id": ident(response.url), "requested_url": url, "title": data.get("name", ""),
                "url": url, "date": str(date.today()), "track_ids": list(tracks)}
    return None


def collect(kind):
    plan = json.loads((WORK / "plan.json").read_text(encoding="utf8"))
    path = WORK / (kind + ".jsonl")
    done_path = WORK / (kind + "_done.json")
    done = set(json.loads(done_path.read_text()) if done_path.exists() else [])
    urls = [u for u in plan[kind + "_urls"] if ident(u) not in done]
    with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(parse, u): u for u in urls}
        for n, future in enumerate(as_completed(futures), 1):
            url = futures[future]
            try:
                row = future.result()
                if row:
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                done.add(ident(url))
            except (requests.RequestException, ValueError, KeyError) as exc:
                print("Skipped", ident(url), type(exc).__name__, flush=True)
            if n % 100 == 0:
                done_path.write_text(json.dumps(sorted(done)), encoding="utf8")
                print(kind, n, "/", len(urls), flush=True)
    done_path.write_text(json.dumps(sorted(done)), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["discover", "test", "train"])
    action = parser.parse_args().action
    discover() if action == "discover" else collect(action)
