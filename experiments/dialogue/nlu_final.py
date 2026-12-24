"""Post-fix Vietnamese test. Cases fixed before running; no model tuning on results."""
import json
from pathlib import Path

from assistant.context_nlu import expand
from assistant.seeds import SeedFinder

CASES = [
    ("Cho nhạc lúc làm bài kiểm tra ở nhà", "study"),
    ("Mở nhạc cho giờ ôn thi cuối kỳ", "study"),
    ("Playlist lúc viết luận văn tốt nghiệp", "study"),
    ("Nhạc khi làm bài tập toán", "study"),
    ("Nhạc lúc ngồi lập trình", "work"),
    ("Bật nhạc khi chạy deadline", "work"),
    ("Playlist cho lúc làm báo cáo công việc", "work"),
    ("Nhạc cho lúc họp online", "work"),
    ("Mở nhạc để chợp mắt một chút", "sleep"),
    ("Nhạc cho người bị mất ngủ", "sleep"),
    ("Nhạc lúc trằn trọc ban đêm", "sleep"),
    ("Nhạc để đi ngủ", "sleep"),
    ("Nhạc lúc tập tạ buổi sáng", "exercise"),
    ("Playlist khi chạy bộ", "exercise"),
    ("Nhạc cho buổi tập gym", "exercise"),
    ("Bật nhạc lúc đạp xe tập luyện", "exercise"),
    ("Nhạc cho chuyến lái xe về quê", "drive"),
    ("Playlist cho chuyến road trip", "drive"),
    ("Nhạc cho buổi sinh nhật", "party"),
    ("Bật nhạc lúc tổ chức tiệc", "party"),
    ("Nhạc cho lúc ngắm mưa", "rain"),
    ("Playlist cho ngày mưa", "rain"),
    ("Nhạc cho lễ thành hôn", "wedding"),
    ("Bật nhạc lúc cô dâu chú rể trao nhẫn", "wedding"),
    ("Nhạc để thả lỏng buổi chiều", "relax"),
    ("Playlist cho lúc muốn chữa lành", "relax"),
    ("Nhạc pop của Mỹ Tâm", "none"),
    ("Nhạc rap tiếng Việt", "none"),
    ("Nhạc buồn của Vũ.", "none"),
    ("Cho nhạc jazz trước 2010", "none"),
]


def run():
    finder, rows = SeedFinder(), []
    for text, expected in CASES:
        for enabled in (False, True):
            q = finder.parse(text)
            info = expand(text, q, finder) if enabled else {"source": "rules"}
            soft = q["soft_preferences"]
            labels = soft.get("context", []) + (["relax"] if "relaxing" in soft.get("mood", []) else [])
            ok = expected in labels if expected != "none" else not labels
            rows.append(dict(text=text, expected=expected, enabled=enabled, labels=labels, ok=bool(ok), info=info))
    path = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nlu_final.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    for enabled in (False, True):
        subset = [r for r in rows if r["enabled"] == enabled]
        print(enabled, sum(r["ok"] for r in subset), "/", len(subset), flush=True)


if __name__ == "__main__":
    run()
