"""Hand-written integration cases. Check the requested state and hard constraints, not listener sentiment."""
import json
import sys
from music_conversation.experimental_engine import MusicEngine
from music_conversation.relevance import ROOT
from music_conversation.scoring import MODELS
from music_conversation.seeds import matches

# Each entry has the turns, expected hard and soft fields, and expected final action.
CASES = [
    (["Bước Qua Nhau của Vũ.", "Chỉ tiếng Việt, không rap, ưu tiên sau 2020"],
     {"language":["vi"], "exclude_genres":["rap"]}, {"year_min":2021}, "rank"),
    (["Nhạc Việt để học bài", "Chọn 2", "Nhẹ nhàng hơn, không rock"],
     {"language":["vi"], "exclude_genres":["rock"]}, {"context":["study"], "mood":["gentle"]}, "rank"),
    (["Em Gái Mưa", "Chọn bài 1", "Ưu tiên nhạc V-Pop, không rap"],
     {"exclude_genres":["rap"]}, {"genres":["vpop"]}, "rank"),
    (["Nhạc Việt buồn", "Chọn 1", "Đổi sang tiếng Anh, vẫn nhẹ nhàng"],
     {"language":["en"]}, {"mood":["gentle"]}, "rank"),
    (["Z6ZZACB6", "Sau năm 2019", "Trước năm 2010"],
     {"year_min":2020}, {}, "clarify"),
    (["Z6ZZACB6", "Thích bài thứ 2", "Thêm bài khác, không lấy rap"],
     {"exclude_genres":["rap"]}, {}, "rank"),
    (["Nhạc Việt để chạy bộ", "Chọn 1", "Bỏ qua bài đầu", "Gợi ý tiếp, ưu tiên sau 2018"],
     {"language":["vi"]}, {"context":["exercise"], "year_min":2019}, "rank"),
    (["Nhạc Việt buồn", "Chọn 1", "Đặt lại", "Thêm nữa"], {}, {}, "clarify"),
]


def run(folder, live):
    chosen = json.loads((folder/"selection.json").read_text())["choice"]
    model = MODELS[int(chosen["label"]=="large")]
    # Exercise scoring even if the development winner is M7.
    alpha = chosen["alpha"] if chosen["alpha"] < 1 else .5
    engine = MusicEngine(score_model=model,alpha=alpha)
    cases = []
    for texts, hard, soft, action in CASES:
        session = engine.session()
        history, logs = set(), []
        for i,text in enumerate(texts):
            kw = {} if live and i == len(texts)-1 else {"generate":None}
            trace = {}
            r = engine.reply(session,text,trace=trace,**kw)
            if r["status"] == "reset":
                history.clear()
            ids = [t["track_id"] for t in r["items"]]
            assert not history.intersection(ids) and len(set(ids)) == len(ids)
            assert not set(r["excluded_ids"]).intersection(ids)
            assert all(matches(engine.finder.rows[engine.finder.lookup[x]],r["hard_constraints"]) for x in ids)
            history.update(ids)
            logs.append(dict(text=text, status=r["status"], mode=r["mode"], ids=ids, fallback=r["fallback"],
                             hard=r["hard_constraints"], soft=r["soft_preferences"], seeds=r["seed_ids"],
                             pool=trace.get("pool"), scores=trace.get("scores")))
        ok = (r["status"] in ("ready","shortfall") if action=="rank" else r["status"]==action)
        ok = ok and hard==r["hard_constraints"] and soft==r["soft_preferences"]
        ok = ok and all(t["status"]!="clarify" for t in logs[:-1])
        if "Thích bài thứ 2" in texts:
            ok = ok and logs[0]["ids"][1] in r["liked_ids"]
        if "Bỏ qua bài đầu" in texts:
            ok = ok and logs[1]["ids"][0] in session.blocked
        cases.append(dict(turns=logs,passed=ok,expected=[hard,soft,action]))
        print(len(cases),ok,r["status"],r["mode"],len(ids),logs[-1]["hard"],logs[-1]["soft"],flush=True)
    if live:
        with (folder/"dialogues.json").open("x",encoding="utf8") as f:
            json.dump(dict(model=model,alpha=alpha,cases=cases),f,ensure_ascii=False,indent=1)


if __name__ == "__main__":
    if not __debug__ or not sys.argv[1].isidentifier():
        raise ValueError("Invalid run")
    run(ROOT/sys.argv[1], "--live" in sys.argv)
