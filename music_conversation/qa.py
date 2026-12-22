"""Independent adversarial and session checks; reports failures without changing labels."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from music_conversation.benchmark import ROOT, evaluate
from music_conversation.experimental_engine import MusicEngine


def adversarial(finder):
    results = []
    for line in (ROOT / "tests/adversarial.tsv").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#") or "|" not in line:
            continue
        query, label = line.split("|", 1)
        try:
            if label == "invalid":
                try:
                    finder.parse(query)
                    errors = {"invalid": "accepted"}
                except ValueError:
                    errors = {}
            elif label in ("unknown", "no_reset"):
                q = finder.parse(query)
                bad = q["intent"] == "reset" or (label == "unknown" and
                      bool(q["hard_constraints"] or q["similar_artists"]))
                errors = {"unexpected": q} if bad else {}
            else:
                errors = evaluate(finder, query, "X=conflict" if label == "conflict" else label, partial=True)
        except Exception as exc:
            errors = {"exception": repr(exc)}
        results.append(dict(query=query, expected=label, errors=errors))
    return results


def sessions(engine, count=50):
    rng = random.Random(20261221)
    results = []
    for i in range(count):
        c = engine.session()
        seed = rng.choice(["Z6ZZACB6", "Z860A6I9", "Z9ZC66CW"])
        lang = rng.choice(["Việt", "Anh"])
        n = rng.choice([1, 3, 5])
        genre = rng.choice(["rap", "jazz", "bolero"])
        turns = [seed, f"Chỉ {n} bài nhạc {lang}", f"Không nghe {genre}", "Gợi ý tiếp"]
        shown, errors = set(), []
        for j, query in enumerate(turns):
            reply = engine.reply(c, query, generate=None)
            ids = [r["track_id"] for r in reply["items"]]
            if len(ids) != len(set(ids)) or shown.intersection(ids):
                errors.append(f"duplicate at {j}")
            if j and len(ids) > n:
                errors.append(f"quantity at {j}")
            if j and any(r["track_id"] == seed for r in reply["items"]):
                errors.append(f"seed at {j}")
            if j >= 1:
                expected = "vi" if lang == "Việt" else "en"
                if any(expected not in engine.finder.rows[engine.finder.lookup[x]]["language"] for x in ids):
                    errors.append(f"language at {j}")
            if j >= 2:
                if any(genre not in () and genre in engine.finder.rows[engine.finder.lookup[x]]["genres"] for x in ids):
                    errors.append(f"genre at {j}")
            shown.update(ids)
        results.append(dict(session=i, turns=turns, errors=errors))
    return results


def isolation(engine):
    contexts = [engine.session() for _ in range(10)]
    errors = []
    for i, c in enumerate(contexts):
        c.turn("Z6ZZACB6")
        c.turn("Chỉ tiếng Việt" if i % 2 else "Chỉ tiếng Anh")
    contexts[0].reset()
    for i, c in enumerate(contexts[1:], 1):
        if not c.seeds or c.hard.get("language") != (["vi"] if i % 2 else ["en"]):
            errors.append(i)
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    engine = MusicEngine()
    adv = adversarial(engine.finder)
    multi = sessions(engine)
    isolated = isolation(engine)
    report = dict(adversarial=adv, sessions=multi, isolation_errors=isolated,
                  elapsed_seconds=round(perf_counter()-start, 2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("adversarial", sum(not r["errors"] for r in adv), "/", len(adv),
          "sessions", sum(not r["errors"] for r in multi), "/", len(multi),
          "isolation errors", len(isolated), "seconds", report["elapsed_seconds"])


if __name__ == "__main__":
    main()

