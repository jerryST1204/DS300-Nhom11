"""Public Apple Music editorial playlists mapped to the Zing catalog."""
import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from experiments.dialogue.nct_holdout import ROOT, lines, read
from assistant.nlu import words

OUT = ROOT / "source/apple_holdout"
BASE = "https://music.apple.com"
CURATOR = BASE + "/vn/curator/apple-music-vietnamese-music/1708558134"
SEED = "ds300-apple-editorial-1"


class Pages:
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
            if urlparse(url).netloc != "music.apple.com" or not self.robots.can_fetch("*", url):
                raise ValueError("URL outside permitted public pages")
            time.sleep(max(0, 1 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            response = self.session.get(url, timeout=30, allow_redirects=False)
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            return BeautifulSoup(response.content, "html.parser")
        raise ValueError("Too many redirects")


def track_items(node, playlist_id):
    if isinstance(node, dict):
        if str(node.get("id", "")).startswith("track-lockup - " + playlist_id + " - "):
            artists = [x["title"] for x in node.get("subtitleLinks", []) if x.get("title")]
            yield dict(title=node.get("title", ""), artists=artists)
        else:
            for value in node.values():
                yield from track_items(value, playlist_id)
    elif isinstance(node, list):
        for value in node:
            yield from track_items(value, playlist_id)


def plan():
    soup = Pages().get(CURATOR)
    found = {}
    for a in soup.select("a[href]"):
        url = a["href"].split("?")[0]
        match = re.fullmatch(r"https://music\.apple\.com/vn/playlist/[^/]+/(pl\.[a-f0-9]+)", url)
        if match:
            found[match[1]] = url
    if not found:
        raise ValueError("No editorial playlists found")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "plan.json").open("x", encoding="utf8") as f:
        json.dump(dict(source=CURATOR, date=str(date.today()), seed=SEED,
                       playlists=[dict(id=k, url=found[k]) for k in sorted(found)]),
                  f, ensure_ascii=False, indent=2)
    print("Frozen", len(found), "playlists")


def collect():
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        catalog = defaultdict(list)
        for row in csv.DictReader(f):
            catalog[words(row["title"])].append(row)
    done = {r["id"] for r in lines(OUT / "playlists.jsonl")}
    web = Pages()
    for p in read(OUT / "plan.json")["playlists"]:
        if p["id"] in done:
            continue
        soup = web.get(p["url"])
        script = soup.select_one('script[type="application/json"]')
        if not script:
            raise ValueError("Missing playlist data: " + p["id"])
        items = list(track_items(json.loads(script.get_text()), p["id"]))
        raw = list({(r["title"], tuple(r["artists"])): r for r in items}.values())
        mapped = []
        for item in raw:
            artists = {words(a) for a in item["artists"]}
            matches = [r["track_id"] for r in catalog.get(words(item["title"]), [])
                       if artists and artists == {words(a) for a in r["artist"].split(", ") if a}]
            if len(matches) == 1:
                mapped.append(matches[0])
        with (OUT / "playlists.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(**p, raw=raw, mapped=list(dict.fromkeys(mapped))),
                               ensure_ascii=False) + "\n")
        print(p["id"], len(raw), len(mapped), flush=True)


def freeze():
    rows = lines(OUT / "playlists.jsonl")
    if len(rows) != len(read(OUT / "plan.json")["playlists"]):
        raise ValueError("Collection incomplete")
    previous = [set(r["track_ids"]) for r in lines(ROOT / "data/processed/playlists.jsonl")]
    for folder in ("nct_holdout", "nct_holdout_v2", "nct_holdout_v3", "nct_holdout_confirm"):
        previous.extend(set(r["mapped"]) for r in lines(ROOT / "source" / folder / "playlists.jsonl")
                        if len(r["mapped"]) >= 4)
    audit, queries = [], []
    for r in rows:
        ids = set(r["mapped"])
        overlap = max((len(ids & s) / len(ids | s) for s in previous), default=0) if ids else 0
        status = "too_few" if len(ids) < 4 else "near_duplicate" if overlap >= .9 else "accepted"
        audit.append(dict(id=r["id"], mapped=len(ids), max_jaccard=overlap, status=status))
        if status == "accepted":
            ordered = sorted(ids)
            random.Random(f"{SEED}:{r['id']}").shuffle(ordered)
            queries.append(dict(id=r["id"], seeds=ordered[:3], targets=ordered[3:], url=r["url"]))
            previous.append(ids)
    for name, data in (("audit.json", audit), ("queries.json", queries)):
        with (OUT / name).open("x", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print("Accepted", len(queries), "/", len(rows), Counter(r["status"] for r in audit))


def evaluate():
    from time import perf_counter
    from recommendation.evaluator import ndcg_at_k, recall_at_k, hit_rate_at_k
    from assistant.catalog_retrieval import diversify_artists
    from experiments.dialogue.context_study import MusicEngine, artist_names
    from assistant.rerank import rerank

    dest = ROOT / "assistant/results/evaluation/apple_final.jsonl"
    queries, done = read(OUT / "queries.json"), lines(dest)
    if [r["id"] for r in done] != [q["id"] for q in queries[:len(done)]]:
        raise ValueError("Frozen query order changed")
    engine = MusicEngine()
    for q in queries[len(done):]:
        state = dict(status="ready", seed_ids=q["seeds"], excluded_ids=q["seeds"],
                     hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=10)
        _, candidates = engine.retrieve(state)
        pool = candidates[:20]
        base = [r["track_id"] for r in pool]
        if len(base) != len(set(base)) or set(base) & set(q["seeds"]):
            raise ValueError("Invalid candidate pool")
        m7 = diversify_artists(pool, engine.finder, state, 10)
        start = perf_counter()
        m8, error = rerank(pool, state, seeds=[engine.model.metadata(x) for x in q["seeds"]])
        elapsed = (perf_counter() - start) * 1000
        rankings = dict(M6=base, M7=[r["track_id"] for r in m7], M8=[r["track_id"] for r in m8])
        metrics = {}
        for name, ids in rankings.items():
            artists = {artist_names(engine.model.metadata(x))[0] for x in ids[:10]}
            metrics[name] = dict(ndcg10=ndcg_at_k(ids, q["targets"], 10),
                                 recall10=recall_at_k(ids, q["targets"], 10),
                                 hit10=hit_rate_at_k(ids, q["targets"], 10), unique_artists=len(artists))
        with dest.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(id=q["id"], seeds=q["seeds"], targets=q["targets"],
                                    rankings=rankings, metrics=metrics, fallback=error,
                                    rerank_ms=round(elapsed, 1),
                                    target_in_pool=len(set(base) & set(q["targets"]))),
                               ensure_ascii=False) + "\n")
        print(q["id"], error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "collect", "freeze", "evaluate", "score"))
    action = parser.parse_args().action
    if action in ("plan", "collect", "freeze"):
        {"plan": plan, "collect": collect, "freeze": freeze}[action]()
    elif action == "evaluate":
        evaluate()
    else:
        from experiments.dialogue import nct_evaluate as evaluate
        evaluate.OUT = OUT
        evaluate.DEST = ROOT / "assistant/results/evaluation/apple_external.jsonl"
        evaluate.DEST = ROOT / "assistant/results/evaluation/apple_final.jsonl"
        evaluate.score()
