"""Fixed Vietnamese context and constraint cases, separate from pilot cases."""
import json
from pathlib import Path

from assistant.context_nlu import expand
from assistant.seeds import SeedFinder

CASES = [
    ("Mở nhạc cho lúc giải đề cương ôn thi", "study", {}),
    ("Có playlist nào cho giờ học bài không", "study", {}),
    ("Nhạc để làm bài tập", "study", {}),
    ("Cho nhạc lúc ôn môn đại số", "study", {}),
    ("Nhạc nghe khi làm việc", "work", {}),
    ("Bật nhạc lúc chạy deadline", "work", {}),
    ("Playlist để làm việc ở nhà", "work", {}),
    ("Mình muốn nghe nhạc để dễ ngủ", "sleep", {}),
    ("Mở nhạc lúc đi ngủ", "sleep", {}),
    ("Nhạc cho lúc tập gym", "exercise", {}),
    ("Bật nhạc lúc chạy bộ", "exercise", {}),
    ("Playlist khi lái xe", "drive", {}),
    ("Nhạc cho chuyến đi phượt", "drive", {}),
    ("Nhạc cho buổi tiệc", "party", {}),
    ("Bật nhạc lúc trời mưa", "rain", {}),
    ("Nhạc ngày mưa", "rain", {}),
    ("Nhạc cho đám cưới", "wedding", {}),
    ("Nhạc nghe lúc khuya", "night", {}),
    ("Nhạc pop tiếng Việt", "none", {"genres": ["pop"], "language": ["vi"]}),
    ("Nhạc Việt sau 2020 tránh rap", "none", {"language": ["vi"], "year_min": 2021, "exclude_genres": ["rap"]}),
    ("Chỉ nghe jazz", "none", {"genres": ["jazz"]}),
    ("Nhạc không lời", "none", {"genres": ["instrumental"]}),
    ("Tránh rock và jazz, chỉ nghe pop", "none", {"genres": ["pop"], "exclude_genres": ["rock", "jazz"]}),
    ("Đừng nghe nhạc của Đen Vâu", "none", {"exclude_artists": ["Đen Vâu"]}),
    ("Nhạc trước 2010", "none", {"year_max": 2009}),
    ("Nhạc từ 2015 đến 2020", "none", {"year_min": 2015, "year_max": 2020}),
    ("Nhạc để làm bài lúc khuya", "study", {}),
    ("Nhạc để học bài không rap", "study", {"exclude_genres": ["rap"]}),
]


def run():
    finder = SeedFinder()
    rows = []
    for text, expected, hard in CASES:
        for enabled in (False, True):
            q = finder.parse(text)
            info = expand(text, q, finder) if enabled else {"source": "rules"}
            soft = q["soft_preferences"]
            labels = soft.get("context", [])
            label_ok = expected in labels if expected != "none" else not labels
            hard_ok = q["hard_constraints"] == hard
            rows.append(dict(text=text, expected=expected, hard=hard, enabled=enabled,
                             label_ok=label_ok, hard_ok=hard_ok, intent=q["intent"], info=info))
    path = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nlu_holdout.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    for enabled in (False, True):
        subset = [r for r in rows if r["enabled"] == enabled]
        print(enabled, "context", sum(r["label_ok"] for r in subset), "/", len(subset),
              "hard", sum(r["hard_ok"] for r in subset), "/", len(subset), flush=True)


if __name__ == "__main__":
    run()
