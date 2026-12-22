"""Evaluate session memory on hand-labelled multi-turn requests."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from music_conversation.experimental_engine import MusicEngine
from music_conversation.nlu import words

# Expected properties are specified independently of NLU and ranking.
CASES = [
    (["Chỉ tiếng Việt", "Không nghe rap"], {"language":"vi", "exclude_genre":"rap"}),
    (["Chỉ tiếng Anh", "Không nghe jazz"], {"language":"en", "exclude_genre":"jazz"}),
    (["Nhạc Việt sau 2015", "Tránh rock"], {"language":"vi", "year_min":2016, "exclude_genre":"rock"}),
    (["Nhạc Anh trước 2010", "Không bolero"], {"language":"en", "year_max":2009, "exclude_genre":"bolero"}),
    (["Chỉ tiếng Việt", "Thêm cả tiếng Anh"], {"languages":["vi","en"]}),
    (["Chỉ tiếng Việt", "Đổi sang tiếng Anh"], {"language":"en"}),
    (["Nhạc rap sau 2020", "Không nghe Đen Vâu"], {"genre":"rap", "year_min":2021, "exclude_artist":"đen vâu"}),
    (["Nhạc jazz trước 2000", "Nhẹ nhàng hơn"], {"genre":"jazz", "year_max":1999}),
    (["Nhạc Việt không rap", "Giờ nghe rap cũng được"], {"language":"vi", "allowed_genre":"rap"}),
    (["Nhạc Anh không rock", "Đổi sang nhạc Việt"], {"language":"vi", "exclude_genre":"rock"}),
    (["Nhạc Việt trước 2000", "Không nghe jazz"], {"language":"vi", "year_max":1999, "exclude_genre":"jazz"}),
    (["Nhạc của Mỹ Tâm", "Chỉ 3 bài"], {"artist":"mỹ tâm", "count":3}),
    (["Nhạc của Đen Vâu", "Sau 2015"], {"artist":"đen vâu", "year_min":2016}),
    (["Nhạc bolero", "Trước 2010"], {"genre":"bolero", "year_max":2009}),
    (["Nhạc indie", "Không nghe pop"], {"genre":"indie", "exclude_genre":"pop"}),
    (["Nhạc Việt", "Chỉ 5 bài"], {"language":"vi", "count":5}),
    (["Nhạc Anh", "Chỉ 1 bài"], {"language":"en", "count":1}),
    (["Nhạc rock từ 2010", "Không nghe rap"], {"genre":"rock", "year_min":2010, "exclude_genre":"rap"}),
    (["Nhạc Việt", "Không nghe Mỹ Tâm"], {"language":"vi", "exclude_artist":"mỹ tâm"}),
    (["Nhạc jazz", "Ưu tiên sau 2010"], {"genre":"jazz"}),
]


def satisfies(row, expected):
    if "language" in expected and expected["language"] not in row["language"]:
        return False
    if "languages" in expected and not row["language"].intersection(expected["languages"]):
        return False
    if "genre" in expected and expected["genre"] not in row["genres"]:
        return False
    if expected.get("exclude_genre") in row["genres"]:
        return False
    if "artist" in expected and words(expected["artist"]) not in row["artists"]:
        return False
    if expected.get("exclude_artist") and words(expected["exclude_artist"]) in row["artists"]:
        return False
    if "year_min" in expected and row["year"] < expected["year_min"]:
        return False
    if "year_max" in expected and not 0 < row["year"] <= expected["year_max"]:
        return False
    return True


def run(engine):
    results = []
    for turns, expected in CASES:
        row = dict(turns=turns, expected=expected)
        available = sum(satisfies(r, expected) for r in engine.finder.rows)
        row["catalog_matches"] = available
        for memory in (True, False):
            c = engine.session()
            start = perf_counter()
            reply = None
            for text in turns:
                if not memory:
                    c.reset()
                reply = engine.reply(c, text, generate=None)
            ids = [r["track_id"] for r in reply["items"]]
            checks = [satisfies(engine.finder.rows[engine.finder.lookup[x]], expected) for x in ids]
            count_ok = "count" not in expected or len(ids) == expected["count"]
            row["memory" if memory else "no_memory"] = dict(
                count=len(ids), satisfied=sum(checks), status=reply["status"],
                pass_=(bool(ids) and all(checks) and count_ok) if available else
                      (not ids and reply["status"] == "shortfall"),
                ms=round((perf_counter()-start)*1000, 2))
        results.append(row)
    return dict(scope="Hand-labelled synthetic dialogue constraints; no listener relevance labels",
                n=len(results), memory_pass=sum(r["memory"]["pass_"] for r in results),
                no_memory_pass=sum(r["no_memory"]["pass_"] for r in results), cases=results)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    result=run(MusicEngine())
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print({k:v for k,v in result.items() if k != "cases"})

