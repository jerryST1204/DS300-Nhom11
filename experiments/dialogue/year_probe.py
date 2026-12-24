"""Small diagnostic outside the fixed cases. Year preference only, no listener ratings."""
import json
import sys
from time import perf_counter

from assistant.engine import MusicEngine
from assistant.rerank import ollama
from assistant.evaluate import ROOT


def probe(name):
    dest = ROOT / "results" / (name + ".json")
    if not name.isidentifier() or dest.exists():
        raise ValueError("Choose a new run name")
    engine = MusicEngine()
    session = engine.session()
    session.turn("Z6ZZACB6")
    raw, pool = engine.retrieve(session.turn("ưu tiên sau 2022"))
    assert len(raw) == 100 and len(pool) == 20
    years = {r["track_id"]: r["release_year"] for r in pool}
    rows = []
    for query in ("ưu tiên sau 2022", "ưu tiên trước 2023"):
        c = engine.session()
        c.turn("Z6ZZACB6")
        trace = {}
        start = perf_counter()
        turn = engine.reply(c, query, generate=ollama, trace=trace)
        assert list(years) == trace["pool"]
        prefs = turn["soft_preferences"]
        assert prefs == ({"year_min": 2023} if "sau" in query else {"year_max": 2022})
        def count(ids):
            return sum(years[x] is not None and prefs.get("year_min", 0) <= years[x]
                       <= prefs.get("year_max", 9999) for x in ids)
        ids = [i["track_id"] for i in turn["items"]]
        rows.append(dict(query=query, mode=turn["mode"], fallback=turn["fallback"],
                         total_ms=round((perf_counter()-start)*1000, 2), final_ids=ids,
                         eligible=count(years), m7_hits=count(list(years)[:10]), final_hits=count(ids)))
        print(rows[-1], flush=True)
    dest.write_text(json.dumps(dict(seed="Z6ZZACB6", pool_years=years, probes=rows),
                               ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    probe(sys.argv[1])
