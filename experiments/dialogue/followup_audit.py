"""Audit live rule-based replies on multi-turn constraints; no human labels."""
import json
from pathlib import Path
from time import perf_counter

from assistant.engine import MusicEngine
from assistant.seeds import matches

CASES = [
    [("Gợi ý 3 bài nhạc Việt sau 2020, tránh rap", {"language": ["vi"], "year_min": 2021, "exclude_genres": ["rap"]}),
     ("Cho thêm 3 bài, đừng trùng lần trước", {"language": ["vi"], "year_min": 2021, "exclude_genres": ["rap"]}),
     ("Đổi sang nhạc Anh trước 2010", {"language": ["en"], "year_max": 2009, "exclude_genres": ["rap"]})],
    [("Gợi ý 3 bài nhạc pop", {"genres": ["pop"]}), ("Thêm jazz", {"genres": ["pop", "jazz"]}),
     ("Chỉ rock", {"genres": ["rock"]})],
    [("Gợi ý 3 bài nhạc của Mỹ Tâm", {"artists": ["Mỹ Tâm"]}),
     ("Không nghe Mỹ Tâm nữa", {"exclude_artists": ["Mỹ Tâm"]}),
     ("Ưu tiên Sơn Tùng M-TP", {"exclude_artists": ["Mỹ Tâm"]})],
    [("Gợi ý 3 bài nhạc Việt, tránh rap", {"language": ["vi"], "exclude_genres": ["rap"]}),
     ("Không cần nhạc Việt nữa", {"exclude_genres": ["rap"]}),
     ("Cho rap cũng được", {})],
    [("Gợi ý 3 bài nhạc buồn", {}), ("Bớt buồn hơn", {}), ("Cho thêm 3 bài", {})],
]


def run():
    engine, results = MusicEngine(adaptive=True), []
    for case in CASES:
        session = engine.session()
        seen = set()
        for query, expected in case:
            start = perf_counter()
            reply = engine.reply(session, query)
            ms = (perf_counter() - start) * 1000
            ids = [r["track_id"] for r in reply["items"]]
            hard = reply["hard_constraints"]
            state_ok = all(set(hard.get(k, [])) == set(v) if isinstance(v, list)
                           else hard.get(k) == v for k, v in expected.items())
            if query == "Không nghe Mỹ Tâm nữa":
                state_ok &= not hard.get("artists")
            if query == "Không cần nhạc Việt nữa":
                state_ok &= not hard.get("language")
            if query == "Cho rap cũng được":
                state_ok &= not hard.get("exclude_genres")
            if query in ("Bớt buồn hơn", "Cho thêm 3 bài") and case is CASES[-1]:
                state_ok &= "sad" not in reply["soft_preferences"].get("mood", [])
            violations = sum(not matches(engine.finder.rows[engine.finder.lookup[x]], hard) for x in ids)
            repeats = len(set(ids) & seen) + len(ids) - len(set(ids))
            results.append(dict(query=query, status=reply["status"], state_ok=bool(state_ok),
                                violations=violations, repeats=repeats, count=len(ids),
                                ms=round(ms, 2)))
            seen.update(ids)
    return results


if __name__ == "__main__":
    rows = run()
    path = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/followup_audit.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    print("State correct", sum(r["state_ok"] for r in rows), "/", len(rows),
          "violations", sum(r["violations"] for r in rows), "repeats", sum(r["repeats"] for r in rows),
          "shortfall", sum(r["status"] == "shortfall" for r in rows))
