"""Resolve source song IDs through the canonical links published by Zing."""
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
from collect import WORK, get, ident, lines
import requests


def resolve(key):
    if not re.fullmatch(r"[a-zA-Z0-9]+", key):
        raise ValueError(key)
    try:
        page = get(f"https://m.zingmp3.vn/bai-hat/{key}.html")
    except requests.RequestException:
        return key, ""
    soup = BeautifulSoup(page.content, "html.parser")
    link = soup.select_one('link[rel="canonical"]')
    url = link.get("href", "") if link else ""
    if not url.startswith("https://zingmp3.vn/bai-hat/"):
        return key, ""
    og = soup.select_one('meta[property="og:url"]')
    if og and ident(og["content"]) != ident(url):
        return key, ""
    return key, ident(url)


if __name__ == "__main__":
    path = WORK / "audio_ids.jsonl"
    done = {r["id"] for r in lines(path) if r["canonical"]}
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        keys = [r["zing_song_id"] for r in csv.DictReader(f)
                if r["status"] == "success" and r["zing_song_id"] not in done]
    with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(3) as pool:
        for n, (key, canonical) in enumerate(pool.map(resolve, keys), 1):
            print(json.dumps(dict(id=key, canonical=canonical)), file=out, flush=True)
            if n % 500 == 0:
                print(n, len(keys), flush=True)
