"""Optional local classifier. Only an allowlisted soft preference may be added."""
import json
import re
from http.client import HTTPException
from time import perf_counter
from urllib.request import Request, urlopen
from assistant.nlu import words
from assistant.rerank import ACTIVE_MODEL, OPTIONS

LABELS = ("study","work","sleep","exercise","drive","party","rain","wedding","night","relax","none")

def classify(text):
    prompt = ("Classify the explicit listening situation in Vietnamese. "
              "sleep includes falling asleep or insomnia, exercise includes lifting weights and cardio, work includes programming, wedding includes exchanging rings, "
              "drive includes road trips. relax includes healing and unwinding. Genre, artist or mood alone means none. "
              "Use none if uncertain. Return one label. " + ", ".join(LABELS)
              + "\n" + json.dumps(text, ensure_ascii=False))
    payload = dict(model=ACTIVE_MODEL, prompt=prompt, stream=False,
                   format={"type":"string","enum":LABELS}, options={**OPTIONS,"num_predict":12})
    req = Request("http://127.0.0.1:11434/api/generate",json.dumps(payload).encode(),
                  {"Content-Type":"application/json"})
    with urlopen(req,timeout=8) as f:
        return json.loads(json.load(f)["response"])

def expand(text, q, finder):
    key = words(text)
    soft = q["soft_preferences"]
    if (q["intent"] not in ("clarify","recommend") or q.get("seed_id") or q["conflicts"]
            or soft.get("context") or soft.get("exclude_context") or q["similar_artists"]
            or re.search(r'["“”]', text)
            or re.search(r"\b(?:cua|ten bai|khong|dung|tranh|loai tru)\b", key)
            or (q["titles"] and (q["titles"] != [key] or key in finder.by_title))
            or not re.search(r"\b(?:nhac|playlist|nghe|bai|mo gi|giac|chop mat|cardio|nang ta|le duong)\b", key)
            or not re.search(r"\b(?:de|cho|luc|khi|dang|hop|tap|on|chua lanh|cardio|road trip|nham|ru|trao|mua|phuot|nang ta|sinh nhat|tran troc|le duong|trong|tren|vao)\b", key)):
        return dict(source="rules")
    if "chua lanh" in key and not soft.get("mood"):
        q.update(intent="recommend", titles=[])
        soft["mood"] = ["relaxing"]
        return dict(source="rules", label="relax")
    start = perf_counter()
    try:
        label = classify(text)
        if label not in LABELS:
            raise ValueError("unsupported label")
        if label != "none":
            q.update(intent="recommend",titles=[])
            if label == "relax":
                soft.setdefault("mood", []).append("relaxing")
            else:
                soft["context"] = [label]
        result = dict(source="llm", label=label, model=ACTIVE_MODEL)
    except (OSError,HTTPException,ValueError,KeyError,TypeError,RecursionError) as exc:
        result = dict(source="rules",fallback=type(exc).__name__)
    result["ms"] = round((perf_counter()-start)*1000,1)
    return result
