"""A separate fixed set of indirect Vietnamese listening situations."""
import json
from pathlib import Path
from assistant.context_nlu import expand
from assistant.seeds import SeedFinder

CASES = [
    ("Nhạc để đọc sách ôn kiểm tra", "study"),
    ("Bật nhạc khi ngồi làm đề cương", "study"),
    ("Playlist cho lúc luyện đề đại học", "study"),
    ("Nhạc lúc ngồi viết luận văn", "study"),
    ("Nhạc cho khi lập trình cả chiều", "work"),
    ("Bật nhạc khi họp online ở công ty", "work"),
    ("Playlist cho lúc làm báo cáo công việc", "work"),
    ("Nhạc lúc xử lý hồ sơ ở văn phòng", "work"),
    ("Nhạc để dễ chợp mắt", "sleep"),
    ("Bật nhạc khi nằm trằn trọc", "sleep"),
    ("Playlist cho người mất ngủ", "sleep"),
    ("Nhạc khi tập tạ ở phòng fitness", "exercise"),
    ("Bật nhạc lúc đạp xe tập luyện", "exercise"),
    ("Playlist cho buổi tập cardio", "exercise"),
    ("Nhạc cho chuyến road trip", "drive"),
    ("Bật nhạc lúc chạy ô tô đường dài", "drive"),
    ("Nhạc cho buổi sinh nhật bạn mình", "party"),
    ("Playlist cho lúc mở tiệc sinh nhật", "party"),
    ("Nhạc cho lúc ngắm mưa qua cửa sổ", "rain"),
    ("Bật nhạc khi trời đổ mưa", "rain"),
    ("Nhạc cho buổi lễ thành hôn", "wedding"),
    ("Playlist lúc cô dâu chú rể trao nhẫn", "wedding"),
    ("Nhạc để thả lỏng sau ngày dài", "relax"),
    ("Bật nhạc khi muốn chữa lành", "relax"),
    ("Nhạc pop của Mỹ Tâm", "none"),
    ("Playlist rap tiếng Việt", "none"),
    ("Nhạc buồn của Vũ.", "none"),
    ("Bài hát jazz năm 2019", "none"),
]


def run():
    path = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nlu_paraphrases.jsonl"
    old = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    if [r["text"] for r in old] != [t for t, _ in CASES[:len(old)]]:
        raise ValueError("Case list changed")
    finder = SeedFinder()
    with path.open("a", encoding="utf8") as f:
        for text, expected in CASES[len(old):]:
            for enabled in (False, True):
                q = finder.parse(text)
                info = expand(text, q, finder) if enabled else {"source": "rules"}
                soft = q["soft_preferences"]
                labels = soft.get("context", []) + (["relax"] if "relaxing" in soft.get("mood", []) else [])
                ok = expected in labels if expected != "none" else not labels
                row = dict(text=text, expected=expected, enabled=enabled, labels=labels, ok=bool(ok), info=info)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if not enabled:
                    rule = row
                else:
                    # Resume only at complete pairs.
                    print(expected, rule["ok"], row["ok"], flush=True)


if __name__ == "__main__":
    run()
