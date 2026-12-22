"""Recompute quality checks and diversity from a completed replay, without Ollama."""
import csv
import json
import sys
from statistics import mean

from load_data import load_catalog
from music_recommendation.models.mmr import MMR
from music_conversation.evaluate import ROOT, expected, summarize
from music_conversation.seeds import SeedFinder, matches


def audit(name):
    if not name.isidentifier():
        raise ValueError("Invalid run name")
    report = json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))
    with (ROOT / "tests/cases.csv").open(encoding="utf-8-sig") as f:
        frozen = list(csv.DictReader(f))
    finder = SeedFinder()
    by_id = {x["track_id"]: x for x in finder.rows}
    assert len(report["cases"]) == len(frozen) == 30
    assert report["summary"] == summarize(report["cases"], by_id.__getitem__)
    for ref, case in zip(frozen, report["cases"], strict=True):
        assert (ref["id"], ref["expected"]) == (case["id"], case["goal"])
        assert ref["turns"].split("|") == [t["text"] for t in case["turns"]]
        assert case["passed"] == expected(case["goal"], case["turns"], by_id.__getitem__)
        history = set()
        for t in case["turns"]:
            if t["status"] == "reset":
                history.clear()
            assert set(t["seed_ids"] + t["choices"]) <= by_id.keys()
            if "pool" not in t:
                assert not t["items"]
                continue
            raw, pool, items = t["m6"], t["pool"], t["items"]
            assert len(raw) == len(set(raw)) <= 100 and set(raw) <= by_id.keys()
            excluded = set(t["excluded_ids"])
            assert history | set(t["seed_ids"]) <= excluded
            assert pool == [x for x in raw if x not in excluded and matches(by_id[x], t["hard_constraints"])][:20]
            assert len(items) == len(set(items)) == min(10, len(pool))
            assert set(items) <= set(pool)
            assert t["mode"] == ("M7" if t["fallback"] else "M8")
            if t["fallback"]:
                assert items == pool[:10]
            history.update(items)

    tracks, vectors, masks = load_catalog()
    metric = MMR([t["track_id"] for t in tracks], vectors["emotion"], masks["emotion"])
    live = [t for c in report["cases"] for t in c["turns"] if t["mode"] == "M8" and t["run"] == "ollama"]
    print("Verified 30 cases, including all stored IDs, constraints and fallback orders.")
    print("Paired successful live turns:", len(live))
    if live:
        for key in ("m6", "pool", "items"):
            print(key, "ILD@10", round(mean(metric.diversity_at_10(t[key]) for t in live), 5))
        print("Mean number retained in Top 10", round(mean(
            len(set(t["pool"][:10]) & set(t["items"])) for t in live), 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    audit(sys.argv[1])
