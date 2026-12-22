"""Measure runtime and constraint checks on fixed scenarios, without LLM or test tuning."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
import numpy as np
from music_conversation.experimental_engine import MusicEngine

# Independent expectations for operational checks.
QUERIES = [
    ("Gợi ý 5 bài nhạc Việt", "vi", None),
    ("Gợi ý 5 bài nhạc Anh", "en", None),
    ("Nhạc Việt không nghe rap", "vi", "rap"),
    ("Nhạc Anh không nghe jazz", "en", "jazz"),
    ("Nhạc Việt để học bài", "vi", None),
    ("Nhạc Anh cho buổi tiệc", "en", None),
    ("Nhạc Việt sau 2015", "vi", None),
    ("Nhạc Việt không remix", "vi", None),
    ("Nhạc của Mỹ Tâm", None, None),
    ("Nhạc của Đen Vâu", None, None),
]


def run(engine):
    times, cases = [], []
    for seed in (None, "Z6ZZACB6", "Z860A6I9"):
        for query, language, excluded_genre in QUERIES:
            c = engine.session()
            if seed:
                c.turn(seed)
            start = perf_counter()
            reply = engine.reply(c, query, generate=None)
            elapsed = (perf_counter()-start)*1000
            times.append(elapsed)
            ids = [r["track_id"] for r in reply["items"]]
            violations = 0
            for code in ids:
                row = engine.finder.rows[engine.finder.lookup[code]]
                violations += bool(language and language not in row["language"])
                violations += bool(excluded_genre and excluded_genre in row["genres"])
            cases.append(dict(seed=seed, query=query, status=reply["status"], count=len(ids),
                              invalid=sum(x not in engine.finder.lookup for x in ids),
                              duplicates=len(ids)-len(set(ids)), violations=violations,
                              ms=round(elapsed, 2)))
    return dict(scope="Synthetic operational scenarios; no human relevance labels; LLM disabled",
                p50_ms=round(float(np.percentile(times, 50)), 2),
                p95_ms=round(float(np.percentile(times, 95)), 2), cases=cases,
                violations=sum(x["violations"] for x in cases),
                invalid=sum(x["invalid"] for x in cases),
                duplicates=sum(x["duplicates"] for x in cases),
                empty=sum(not x["count"] for x in cases))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = run(MusicEngine(adaptive=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print({k:v for k,v in result.items() if k != "cases"})


if __name__ == "__main__":
    main()

