"""Offline pilot. Only propose a soft context when rules have no context."""
import json
from time import perf_counter
from urllib.request import Request, urlopen
from assistant.nlu import MusicNLU
from assistant.rerank import MODEL, OPTIONS
from experiments.dialogue.context_study import ROOT

LABELS = ["study","work","sleep","exercise","drive","party","rain","wedding","night","none"]
CASES = [
    ("Cần nhạc để ôn thi cuối kỳ", "study"),
    ("Mở gì lúc mình đọc giáo trình với", "study"),
    ("Cho mình playlist ngồi code cả sáng", "work"),
    ("Bật nhạc lúc soạn báo cáo ở văn phòng", "work"),
    ("Tìm vài bài ru mình vào giấc", "sleep"),
    ("Mình trằn trọc mãi muốn dễ chợp mắt", "sleep"),
    ("Kiếm mấy bài để nâng tạ", "exercise"),
    ("Cần nhịp mạnh cho buổi cardio", "exercise"),
    ("Cho nhạc nghe trên hành trình phượt bằng xe máy", "drive"),
    ("Kiếm playlist cho chuyến road trip", "drive"),
    ("Mở nhạc cho cả hội nhảy trong sinh nhật", "party"),
    ("Bạn bè tụ tập ăn mừng, cho nhạc quẩy", "party"),
    ("Ngoài cửa sổ mưa rả rích, nghe gì hợp?", "rain"),
    ("Cho nhạc hợp lúc ngắm mưa phùn", "rain"),
    ("Chọn bài cho cô dâu bước vào lễ đường", "wedding"),
    ("Nhạc cho lúc hai người trao nhẫn thành hôn", "wedding"),
    ("Cho vài bài của Mỹ Tâm", "none"),
    ("Nhạc Việt không remix", "none"),
    ("Nhạc để học bài", "study"),
    ("Nhạc đi phượt", "drive"),
    ("Nhạc cho buổi tiệc", "party"),
    ("Nhạc để ngủ", "sleep"),
    ("Gợi ý nhạc jazz", "none"),
    ("Cho tôi nhạc không lời", "none"),
]

def propose(text):
    prompt = ("Classify the intended listening situation in Vietnamese. "
              "Use none if unspecified. drive includes road trips. Return a single label as JSON string. "
              + ", ".join(LABELS) + "\n" + json.dumps(text,ensure_ascii=False))
    payload=dict(model=MODEL,prompt=prompt,stream=False,format={"type":"string","enum":LABELS},
                 options={**OPTIONS,"num_predict":12})
    req=Request("http://127.0.0.1:11434/api/generate",json.dumps(payload).encode(),
                {"Content-Type":"application/json"})
    with urlopen(req,timeout=60) as f:
        label=json.loads(json.load(f)["response"])
    if label not in LABELS:
        raise ValueError("unknown label")
    return label

def run():
    parser=MusicNLU()
    with (ROOT/"context_intent24.jsonl").open("x",encoding="utf8") as f:
        for text,expected in CASES:
            q=parser.parse(text)
            rule=q["soft_preferences"].get("context",["none"])[0]
            start=perf_counter()
            error=None
            try:
                predicted=propose(text) if rule=="none" else rule
            except (OSError,ValueError,KeyError,TypeError) as exc:
                predicted,error=rule,type(exc).__name__
            row=dict(text=text,expected=expected,rule=rule,combined=predicted,error=error,
                     seconds=round(perf_counter()-start,3))
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            f.flush()
            print(expected,rule,predicted,error,flush=True)

if __name__=="__main__":
    run()
