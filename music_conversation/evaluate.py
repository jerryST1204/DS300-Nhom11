"""Replay the frozen conversations. Never train or touch the TV2 Test split."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter
from statistics import median, quantiles

from music_conversation.experimental_engine import MusicEngine
from music_conversation.rerank import MODEL, OPTIONS, TIMEOUT, ollama
from music_conversation.seeds import matches

ROOT = Path(__file__).parent


def simulated(error):
    def generate(prompt, size):
        if error == "timeout":
            raise TimeoutError()
        return {"invalid_json": "{", "unknown_id": "[999]", "duplicate_id": "[1,1]"}[error]
    return generate


def expected(goal, turns, get):
    r = turns[-1]
    ids, hard = r["items"], r["hard_constraints"]
    choices = [get(x) for x in r["choices"]]
    rows = [get(x) for x in ids]
    if goal.startswith("seed="):
        return r["seed_ids"] == [goal[5:]] and bool(ids)
    if goal.startswith("fallback_"):
        return r["fallback"] == goal[9:] and ids == r["pool"][:10] and bool(ids)
    if goal in ("ask_version", "confirm_vi_vpop", "confirm_genre", "confirm_en", "confirm_artist"):
        if r["status"] != "confirm" or not choices or r["seed_ids"]:
            return False
        if goal == "ask_version":
            return len(choices) > 1
        return all({"confirm_vi_vpop": "vi" in x["language"] and "vpop" in x["genres"],
                    "confirm_genre": "tru_tinh" in x["genres"], "confirm_en": "en" in x["language"],
                    "confirm_artist": "le quyen" in x["artists"]}[goal] for x in choices)
    if goal in ("ask_seed", "clarify_mood"):
        return r["status"] == "clarify" and not r["seed_ids"]
    if goal == "clarify_conflict":
        return r["status"] == "clarify" and bool(r["message"]) and not ids
    if goal == "year_lt_2000_or_shortfall":
        return hard.get("year_max") == 1999 and all(0 < x["year"] < 2000 for x in rows) and (
            len(ids) == 10 or r["status"] == "shortfall")
    if goal == "replace_language_en":
        return hard.get("language") == ["en"] and all("en" in x["language"] for x in rows) and (
            bool(ids) or (r["status"] == "shortfall" and not r["pool"]))
    if not ids:
        return False
    if goal == "no_repeat":
        return bool(turns[0]["items"]) and set(ids).isdisjoint(turns[0]["items"])
    if goal == "exclude_first":
        return turns[1]["status"] == "feedback" and turns[0]["items"][0] not in ids
    if goal == "vi_year_gt_2020":
        return hard.get("year_min") == 2021 and hard.get("language") == ["vi"] and all(
            "vi" in x["language"] and x["year"] > 2020 for x in rows)
    if goal == "exclude_rap":
        return "rap" in hard.get("exclude_genres", []) and all(x["genres"] and "rap" not in x["genres"] for x in rows)
    if goal == "exclude_artist":
        return "Trường Vũ" in hard.get("exclude_artists", []) and all("truong vu" not in x["artists"] for x in rows)
    raise ValueError(goal)


def latency(values):
    if not values:
        return None
    return dict(n=len(values), p50=round(median(values), 2), p95=round(
        quantiles(values, n=100, method="inclusive")[94] if len(values)>1 else values[0], 2))


def summarize(cases, get):
    turns = [t for c in cases for t in c["turns"]]
    ranked = [t for t in turns if "pool" in t and t["run"] != "simulated"]
    live = [t for t in ranked if t["run"] == "ollama" and len(t["pool"]) >= 2]
    stats = dict(passed=sum(c["passed"] for c in cases), cases=len(cases), turns=len(turns),
                 failed=[c["id"] for c in cases if not c["passed"]],
                 seed_correct=sum(c["passed"] for c in cases if c["goal"].startswith("seed=")),
                 asks_correct=sum(c["passed"] for c in cases if c["goal"].startswith(("confirm_", "clarify_", "ask_"))),
                 asks_total=sum(c["goal"].startswith(("confirm_", "clarify_", "ask_")) for c in cases),
                 simulated=sum(t["run"]=="simulated" for t in turns),
                 live_calls=len(live), fallbacks=sum(bool(t["fallback"]) for t in live),
                 live_ms=latency([t["total_ms"] for t in live]),
                 llm_ms=latency([t["rerank_ms"] for t in live]),
                 dialogue_ms=latency([t["total_ms"] for t in turns if "pool" not in t]),
                 retrieval_ms=latency([t["retrieval_ms"] for t in ranked]))
    for key in ("m6", "pool", "items"):
        counts = dict(turns=len(ranked), items=0, invalid=0, repeated=0, forbidden=0,
                      empty=0, short=0, satisfied=0, constrained=0, constrained_ok=0)
        for t in ranked:
            ids = t[key][:10]
            forbidden = sum(x in t["excluded_ids"] or not matches(get(x), t["hard_constraints"]) for x in ids)
            counts["items"] += len(ids)
            counts["invalid"] += sum(x not in t["m6"] for x in ids)
            counts["repeated"] += len(ids)-len(set(ids))
            counts["forbidden"] += forbidden
            counts["empty"] += not ids
            counts["short"] += len(ids)<10
            ok = bool(ids) and not forbidden
            counts["satisfied"] += ok
            if t["hard_constraints"]:
                counts["constrained"] += 1
                counts["constrained_ok"] += ok
        stats[key] = counts
    stats["changed_order"] = sum(t["items"] != t["pool"][:10] for t in live)
    return stats


def run(name, live):
    dest = ROOT / "results" / (name + ".json")
    if dest.exists() or not name.isidentifier():
        raise ValueError("Choose a new run name")
    m = MusicEngine()
    def get(code):
        return m.finder.rows[m.finder.lookup[code]]
    cases = []
    report = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                  version=m.model.version_label, model=MODEL if live else None, options=OPTIONS,
                  timeout_s=TIMEOUT, cases=cases)
    with (ROOT / "tests/cases.csv").open(encoding="utf-8-sig") as f:
        for c in csv.DictReader(f):
            conv = m.session()
            goal = c["expected"]
            mock = goal.startswith("fallback_")
            gen = simulated(goal[9:]) if mock else ollama if live else None
            turns = []
            for text in c["turns"].split("|"):
                trace = {}
                start = perf_counter()
                r = m.reply(conv, text, generate=gen, trace=trace)
                t = {k:r[k] for k in ("status","seed_ids","hard_constraints","soft_preferences",
                     "excluded_ids","message","mode","fallback")}
                t.update(trace, text=text, total_ms=round((perf_counter()-start)*1000,2),
                         run="simulated" if mock else "ollama" if live else "offline",
                         items=[x["track_id"] for x in r["items"]],
                         choices=[x["track_id"] for x in r["choices"]])
                turns.append(t)
            passed = expected(goal, turns, get)
            cases.append(dict(id=c["id"], goal=goal, passed=passed, turns=turns))
            print(c["id"], passed, t["status"], len(t["items"]), t["fallback"], flush=True)
            report["summary"] = summarize(cases,get)
            dest.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    print(report["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    run(args.name, args.live)
