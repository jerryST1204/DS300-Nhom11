import json
from experiments.dialogue.context_intent_pilot import CASES
from assistant.lab import dispatch
from experiments.dialogue.context_study import ROOT

def run(cases, filename):
    with (ROOT/filename).open("x",encoding="utf8") as f:
        for i,(text,expected) in enumerate(cases):
            for enabled in [False,True]:
                result=dispatch(dict(session=f"pilot{i:026d}{int(enabled)}",action="chat",query=text,context_llm=enabled))
                r=result["reply"]
                soft=r["soft_preferences"]
                label=(soft.get("context") or ["relax" if "relaxing" in soft.get("mood",[]) else "none"])[0]
                row=dict(text=text,expected=expected,enabled=enabled,label=label,status=r["status"],
                         ids=[x["track_id"] for x in r["items"]],info=result["trace"].get("context_nlu"))
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
                f.flush()
                if enabled: print(expected,label,r["status"],row["info"],flush=True)

FRESH = [
("Playlist để mình ôn môn xác suất","study"),
("Nhạc cho lúc làm đề thi thử","study"),
("Nghe gì khi đang xử lý email công ty","work"),
("Nhạc cho ca trực ở văn phòng","work"),
("Nhạc để mình thiếp đi nhanh hơn","sleep"),
("Nhạc cho lúc nằm trên giường chờ ngủ","sleep"),
("Nhạc để đạp xe trong phòng tập","exercise"),
("Playlist khi tập squat","exercise"),
("Bật nhạc cho chuyến đi ô tô đường dài","drive"),
("Nhạc lúc cầm lái qua đèo","drive"),
("Nhạc cho lễ thành hôn của chị mình","wedding"),
("Nhạc cho cô dâu chú rể cắt bánh","wedding"),
("Nhạc cho buổi liên hoan cuối năm","party"),
("Playlist để nhảy cùng bạn bè","party"),
("Cho mình nhạc pop tiếng Việt","none"),
("Cho tôi 3 bài nhạc Anh","none"),
("Nhạc jazz để nghe","none"),
("Nhạc của Mỹ Tâm trước 2022","none"),
("Nhạc để học bài không rap","study"),
("Nhạc tập gym tiếng Anh","exercise")]

if __name__=="__main__":
    run(FRESH,"context_fresh20.jsonl")
