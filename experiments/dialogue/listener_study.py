"""Prepare a blinded listening sheet and score completed voluntary ratings."""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from experiments.dialogue.nct_holdout import lines, read
from experiments.dialogue.nct_evaluate import DEST
from assistant.score_relevance import paired

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work/listener_study"
METHODS = ("M6", "M7", "M8")
FIELDS = ("listener", "query_id", "seed_tracks", "track_id", "title", "artist", "url", "rating")


def listening_url(track):
    return track["page_url"] or "https://zingmp3.vn/tim-kiem/tat-ca?q=" + quote(track["title"] + " " + track["artist"])


def prepare():
    rows = lines(DEST)
    if not rows:
        raise ValueError("Run the external evaluation first")
    if WORK.name == "listener_study_final":
        from assistant.catalog_retrieval import diversify_artists
        from assistant.seeds import SeedFinder
        finder = SeedFinder()
        seeded = {r["id"]: r for r in lines(DEST.with_name("seed_rerank_v3.jsonl"))}
        state = dict(hard_constraints={}, soft_preferences={}, similar_artists=[])
        for r in rows:
            pool = [dict(track_id=x) for x in r["rankings"]["M6"]]
            if r["id"] not in seeded:
                raise ValueError("Seed-aware experiment is incomplete")
            r["rankings"]["M7"] = [x["track_id"] for x in diversify_artists(pool, finder, state, 10)]
            trial = seeded[r["id"]]
            r["rankings"]["M8"] = r["rankings"]["M7"] if trial["fallback"] else trial["ranking"]
    else:
        for r in rows:
            if r.get("fallback"):
                r["rankings"]["M8"] = r["rankings"]["M7"]
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = {r["track_id"]: r for r in csv.DictReader(f)}
    WORK.mkdir(parents=True, exist_ok=True)
    sheet, key = WORK / "ratings_template.csv", WORK / "key.json"
    if sheet.exists() or key.exists():
        raise FileExistsError("Study already prepared")
    with sheet.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            seeds = "; ".join(tracks[x]["title"] + " – " + tracks[x]["artist"] for x in r["seeds"])
            ids = sorted({x for m in METHODS for x in r["rankings"][m][:10]})
            random.Random("blind:" + r["id"]).shuffle(ids)
            for code in ids:
                t = tracks[code]
                writer.writerow(dict(listener="", query_id=r["id"], seed_tracks=seeds, track_id=code,
                                     title=t["title"], artist=t["artist"], url=listening_url(t), rating=""))
    key.write_text(json.dumps({r["id"]: {m: r["rankings"][m][:10] for m in METHODS} for r in rows},
                              ensure_ascii=False, indent=2), encoding="utf8")
    print(sheet)


def form(parts=None):
    sheet = WORK / "ratings_template.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = {r["track_id"]: r for r in csv.DictReader(f)}
    seeds = {r["id"]: [dict(title=tracks[x]["title"], artist=tracks[x]["artist"], url=listening_url(tracks[x]))
                       for x in r["seeds"]] for r in lines(DEST)}
    # Keep model names and rankings in key.json, outside the listening form.
    template = ((Path(__file__).resolve().parents[2] / "assistant") / "listener_form.html").read_text(encoding="utf8")
    if parts is not None and not 1 <= parts <= len(seeds):
        raise ValueError("--parts must be between 1 and the number of queries")
    ids = sorted(seeds)
    random.Random(42).shuffle(ids)
    batches = [set(ids[i::parts]) for i in range(parts)] if parts else [set(ids)]
    destinations = [WORK / (f"listen_part_{i + 1:02d}.html" if parts else "listen.html")
                    for i in range(len(batches))]
    if parts and any(dest.exists() for dest in destinations):
        raise FileExistsError("Study parts already exist")
    for batch, dest in zip(batches, destinations):
        data = json.dumps([r for r in rows if r["query_id"] in batch], ensure_ascii=False).replace("<", "\\u003c")
        seed_data = json.dumps({q: seeds[q] for q in sorted(batch)}, ensure_ascii=False).replace("<", "\\u003c")
        dest.write_text(template.replace("__ROWS__", data).replace("__SEEDS__", seed_data), encoding="utf8")
        print(dest)


def ndcg(ids, ratings):
    def dcg(values):
        return sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(values))
    ideal = dcg(sorted(ratings.values(), reverse=True)[:10])
    return dcg([ratings[x] for x in ids[:10]]) / ideal if ideal else 0.0


def score(paths):
    key = read(WORK / "key.json")
    groups = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                listener, q, track = r["listener"].strip(), r["query_id"], r["track_id"]
                if not listener or q not in key or track not in {x for ids in key[q].values() for x in ids}:
                    raise ValueError("Unknown query, track or empty listener code")
                rating = int(r["rating"])
                if rating not in range(4) or track in groups[listener, q]:
                    raise ValueError("Ratings must be unique integers from 0 to 3")
                groups[listener, q][track] = rating
    listeners = sorted({listener for listener, _ in groups})
    if not listeners:
        raise ValueError("No listener ratings")
    values = defaultdict(list)
    zero_ideal = 0
    for (listener, q), ratings in groups.items():
        ranks = key[q]
        if set(ratings) != {x for ids in ranks.values() for x in ids}:
            raise ValueError(f"Incomplete ratings for {listener}, {q}")
        zero_ideal += not any(ratings.values())
        for m in METHODS:
            values[q, m].append(ndcg(ranks[m], ratings))
    covered = [q for q in key if values[q, "M6"]]
    means = {m: [sum(values[q, m]) / len(values[q, m]) for q in covered] for m in METHODS}
    result = dict(listeners=len(listeners), queries=len(covered), available_queries=len(key),
                  complete_listener_query_pairs=len(groups),
                  zero_ideal_pairs=zero_ideal,
                  metric_note="NDCG@10 over the judged candidate pool; zero ideal scores 0. CI resamples queries, conditional on these listeners.",
                  mean_ndcg10={m: sum(v) / len(v) for m, v in means.items()},
                  m8_minus_m7=paired(means["M8"], means["M7"]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "form", "score"))
    p.add_argument("--ratings", type=Path, nargs="+")
    p.add_argument("--output", type=Path, help="Save the aggregate score as JSON")
    p.add_argument("--external-v3", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--apple", action="store_true")
    p.add_argument("--parts", type=int, help="Split the form into this many query groups")
    args = p.parse_args()
    if args.external_v3:
        DEST = ROOT / "assistant/results/evaluation/nct_v3.jsonl"
        WORK = ROOT / ".work/listener_study_v3"
    if args.final:
        DEST = ROOT / "assistant/results/evaluation/nct_v3.jsonl"
        WORK = ROOT / ".work/listener_study_final"
    if args.apple:
        DEST = ROOT / "assistant/results/evaluation/apple_final.jsonl"
        WORK = ROOT / ".work/listener_study_apple"
    if args.action == "prepare":
        prepare()
    elif args.action == "form":
        form(args.parts)
    elif args.ratings:
        result = score(args.ratings)
        if args.output:
            with args.output.open("x", encoding="utf8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
    else:
        p.error("--ratings is required")
