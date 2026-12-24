"""Phase 2. Parse a single Vietnamese turn, without modifying session state."""
import csv
import json
import re
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen


def fold(text):
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


def words(text):
    return " ".join(re.findall(r"\w+", fold(text)))


TERMS = {
    "language": {"vi": "nhac viet|tieng viet|viet nam|viet", "en": "nhac anh|tieng anh|au my"},
    "genres": {"indie_rock": "indie rock", "rap": "rap viet|rap|hip hop", "vpop": "v pop|vpop", "pop": "pop",
               "rock": "rock", "edm": "edm", "bolero": "bolero", "indie": "indie",
               "rnb": "r b|rnb", "ballad": "ballad", "jazz": "jazz", "lofi": "lo fi|lofi",
               "instrumental": "khong loi", "tru_tinh": "tru tinh", "dance": "dance",
               "dan_ca": "dan ca", "acoustic": "acoustic"},
    "mood": {"sad": "buon|tam trang|sau lang", "gentle": "nhe nhang|em diu",
             "happy": "vui ve|vui", "relaxing": "chill|thu gian|tha long|chua lanh", "energetic": "soi dong",
             "nostalgic": "hoai niem", "romantic": "lang man", "tense": "cang thang|bat an",
             "solemn": "trang nghiem|trang trong"},
    "context": {"study": "hoc bai|hoc tap|lam bai|on thi|on mon|lam de thi|lam bai tap|on kiem tra|lam de cuong|luyen de|viet luan van",
                "work": "lam viec|deadline|lap trinh|bao cao cong viec|xu ly ho so|hop online",
                "rain": "troi mua|ngay mua|luc mua|ngam mua|troi do mua",
                "sleep": "di ngu|de ngu|de ngu hon|de ngu ngon|chop mat|tran troc|mat ngu",
                "exercise": "tap gym|chay bo|tap the duc|tap ta|dap xe tap luyen|tap cardio",
                "drive": "lai xe|di phuot|road trip|chay o to", "party": "buoi tiec|to chuc tiec|di tiec|sinh nhat|tiec sinh nhat",
                "wedding": "dam cuoi|le thanh hon|trao nhan", "night": "dem khuya|luc khuya|ban dem"},
}
ALIASES = {alias: (key, value) for key, group in TERMS.items()
           for value, names in group.items() for alias in names.split("|")}
YEAR = r"(?:19|20)\d{2}"
TOKEN = re.compile(
    rf"\b(?:(?:tu )?(?:nam )?{YEAR} (?:den|toi) (?:nam )?{YEAR}|"
    rf"{YEAR} tro (?:di|ve truoc)|"
    rf"(?:sau|truoc|tu|den|nam) (?:nam )?{YEAR}(?: tro (?:di|ve truoc))?|"
    r"khong chi|khong phai|khong loi|khong muon nghe|khong thich|khong|dung|loai tru|loai bo|(?<!the )loai bai|loai ca si|loai nghe si|bo qua|bo|tranh|"
    r"bot|uu tien|ngoai tru|neu co the|bat buoc|chi|nhung|thay bang|giong|tuong tu|"
    r"artisttoken\d+|" + "|".join(sorted(ALIASES, key=len, reverse=True)) + r")\b|[,;!?]"
)
INTENTS = {"reset": r"dat lai|lam lai tu dau|xoa lich su",
           "dislike": r"khong thich bai|bo qua bai|bo bai",
           "like": r"thich bai nay|thich bai dau|luu bai",
           "more": r"ban nao khac|lua chon nua|them nua|them bai|bai khac|goi y tiep|them \d+ bai",
           "update": r"doi sang|thay bang|nhe nhang hon|bo rap|giu nguyen"}
TRACKS = Path(__file__).resolve().parents[1] / "data/processed/tracks.csv"


def infer_intent(text, timeout=8):
    """Only classify unresolved intent. Never grant a model permission to reset a session."""
    from assistant.rerank import ACTIVE_MODEL
    labels = ["recommend", "more", "update", "clarify"]
    payload = dict(model=ACTIVE_MODEL, stream=False, options=dict(num_gpu=0, temperature=0,
                   num_predict=24, num_ctx=2048), format={"type": "object", "properties": {
                   "intent": {"type": "string", "enum": labels}}, "required": ["intent"]},
                   prompt="Ví dụ: Gợi ý tiếp đi => more. Còn lựa chọn nào khác => more. Nhẹ hơn => update. Tìm bài hát => recommend. abc => clarify. Chọn intent: more = xin thêm nhạc, update = sửa sở thích, recommend = tìm nhạc, clarify = không rõ. Chỉ trả JSON intent.\n" + text)
    req = Request("http://127.0.0.1:11434/api/generate", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            label = json.loads(json.load(response)["response"])["intent"]
        if label in labels:
            return label
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


class MusicNLU:
    def __init__(self, catalog=TRACKS, *, tracks=None):
        self.artists, self.titles = {}, {}
        if tracks is None:
            with open(catalog, encoding="utf-8-sig", newline="") as f:
                tracks = list(csv.DictReader(f))
        for row in tracks:
                for name in row["artist"].split(", "):
                    name = name.strip(" ,")
                    self.artists.setdefault(words(name), set()).add(name)
                self.titles.setdefault(words(row["title"]), set()).add(row["title"])

        if "Đen" in self.artists.get("den", set()):
            self.artists.setdefault("den vau", set()).add("Đen Vâu")

    def parse(self, text, *, use_llm=False):
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            raise ValueError("Cần câu truy vấn từ 1 đến 1000 ký tự.")
        text = unicodedata.normalize("NFC", text.strip())
        out = dict(intent="recommend", titles=[], similar_artists=[], hard_constraints={},
                   soft_preferences={}, conflicts=[], source="rules")
        hard, soft = out["hard_constraints"], out["soft_preferences"]
        if re.search(r"\b(?:thoi tiet|phuong trinh|tich phan|may bay|tinh thue|dinh luat|nau nhu the nao|hoc phi|ty gia|tai lieu lich su)\b", words(text)):
            out["intent"] = "clarify"
            return out

        def title(match):
            out["titles"].append(match[1])
            return " titleplaceholder "

        text = re.sub(r'["“]([^"”]+)["”]', title, text)
        raw = fold(text)
        normalized = words(text)
        intent = next((k for k, v in INTENTS.items() if re.search(r"\b(?:" + v + r")\b", normalized)), None)
        if intent == "reset" and not re.fullmatch(r"(?:hay |vui long )?(?:dat lai|lam lai tu dau|xoa lich su)(?: di| nhe| nha)?", normalized):
            intent = None
        # Protect known titles before interpreting embedded words as constraints.
        first = re.split(r"[,;!?]", raw, maxsplit=1)[0]
        part = re.sub(r"^(?:(?:toi )?muon nghe |cho toi nghe |nghe )?(?:bai hat |bai |ca khuc )?", "", first)
        candidate = words(part.split(" cua ")[0])
        if not out["titles"] and re.match(r"^(?:tim|cho toi tim) (?:bai hat|bai|ca khuc) ", first):
            literal = re.sub(r"^(?:tim|cho toi tim) (?:bai hat|bai|ca khuc) ", "", first).split(" cua ")[0]
            if words(literal) in self.titles:
                out["titles"] = sorted(self.titles[words(literal)])
                raw = raw.replace(literal, " titleplaceholder ", 1)
        if " cua " in first and re.match(r"^(?:bai hat|bai|ca khuc) ", first) and candidate and not out["titles"]:
            literal = re.split(r"\s+của\s+|\s+cua\s+", text, flags=re.I)[0]
            literal = re.sub(r"^(?:bài hát|bai hat|bài|bai|ca khúc|ca khuc) ", "", literal, flags=re.I)
            out["titles"] = sorted(self.titles.get(candidate, {literal}))
            raw = raw.replace(part.split(" cua ")[0], " titleplaceholder ", 1)
        elif (candidate in self.titles and not intent and
                (" cua " in first or part != first or len(candidate.split()) >= 3)
                and not re.search(r"\b(?:uu tien|khong nghe|nhac viet|nhac anh)\b", first)):
            out["titles"] = sorted(self.titles[candidate])
            raw = raw.replace(part.split(" cua ")[0], " titleplaceholder ", 1)
        tokens = re.findall(r"\w+|[,;!?]", raw)
        names = []
        i = 0
        while i < len(tokens):
            prefix = " ".join(tokens[max(0, i-4):i])
            explicit = re.search(r"\b(?:cua|ca si|nghe si|giong|tuong tu|tru|tranh|bo|khong nghe|uu tien)$", prefix)
            for end in range(min(len(tokens), i+8), i, -1):
                key = " ".join(tokens[i:end])
                if key in ("toi", "minh", "tui", "ban") and prefix.endswith("cua"):
                    continue
                if key in ALIASES and not re.search(r"\b(?:cua|nghe si|ca si)$", prefix):
                    continue
                if key in self.artists and (explicit or
                        (key not in ALIASES and (key == normalized or prefix.endswith("nghe"))
                         and not TOKEN.search(key) and any(a.casefold() == key or a in text for a in self.artists[key])) or (end-i >= 2 and key not in ALIASES and
                        not TOKEN.search(key) and (i == 0 or tokens[i-1] in ("nghe", "nhac")))):
                    options = self.artists[key]
                    exact = [a for a in options if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.I)]
                    names.append([max(exact, key=len)] if exact else sorted(options))
                    tokens[i:end] = [f"artisttoken{len(names)-1}"]
                    break
            i += 1
        mode = "hard"
        stream = " ".join(tokens)
        last = 0
        for m in TOKEN.finditer(stream):
            if mode == "soft" and re.search(r"\bva nhac\b", stream[last:m.start()]):
                mode = "hard"
            if mode == "exclude" and re.search(r"\b(?:muon|thich|con|ma|van|hay nghe)\b", stream[last:m.start()]):
                mode = "hard"
            last = m.end()
            term = m[0]
            if mode == "soft" and term.startswith("nhac ") and re.search(r"\bva\s*$", stream[:m.start()]):
                mode = "hard"
            if term in {"uu tien", "neu co the"}:
                mode = "soft"
            elif term in {"giong", "tuong tu"}:
                mode = "similar"
            elif term == "bot":
                mode = "exclude"
            elif term in {"chi", "bat buoc", "nhung", "thay bang", "khong chi", ",", ";", "!", "?"}:
                mode = "hard"
            elif term.startswith("artisttoken") and term[11:].isdigit():
                idx = int(term[11:])
                if idx < len(names):
                    if mode == "similar":
                        out["similar_artists"].extend(names[idx])
                    else:
                        dest = soft if mode == "soft" else hard
                        dest.setdefault("exclude_artists" if mode == "exclude" else "artists", []).extend(names[idx])
                mode = "hard"
            elif term in ALIASES:
                key, value = ALIASES[term]
                dest = soft if key in ("context", "mood") or mode == "soft" else hard
                field = ("exclude_" if mode == "exclude" else "") + key
                if value not in dest.setdefault(field, []):
                    dest[field].append(value)
            elif re.search(YEAR, term):
                years = list(map(int, re.findall(YEAR, term)))
                y = years[0]
                lo, hi = y, years[-1]
                if len(years) == 1:
                    if term.startswith(("sau", "tu")) or term.endswith("tro di"):
                        lo, hi = y + int(term.startswith("sau")), None
                    elif term.startswith(("truoc", "den")) or term.endswith("ve truoc"):
                        lo, hi = None, y - int(term.startswith("truoc"))
                dest = soft if mode == "soft" else hard
                if mode == "exclude":
                    dest.setdefault("exclude_year_ranges", []).append([lo, hi])
                else:
                    if lo is not None:
                        dest["year_min"] = max(lo, dest.get("year_min", lo))
                    if hi is not None:
                        dest["year_max"] = min(hi, dest.get("year_max", hi))
            else:
                mode = "exclude"
        for key in ("genres", "language", "artists"):
            if set(hard.get(key, [])) & set(hard.get("exclude_" + key, [])):
                out["conflicts"].append(key)
        if hard.get("year_min", 0) > hard.get("year_max", 9999):
            out["conflicts"].append("year")
        if out["conflicts"]:
            intent = "clarify"
        if not intent and not (hard or soft or out["titles"] or out["similar_artists"]):
            label = infer_intent(text) if use_llm else None
            intent = label or "clarify"
            if label:
                out["source"] = "ollama"
        out["intent"] = intent or "recommend"
        return out



def lyrics_request(text, artists=None):
    """Keep accents for BGE-M3. Parse constraints outside the lyric fragment."""
    if not isinstance(text,str) or len(text)>1000:
        return None
    text = unicodedata.normalize("NFC", text.strip())
    key = fold(text)
    if re.search(r"\b(?:khong loi|khong tim theo loi)\b", key):
        return None
    quote = re.search(r"\b(?:co cau|nho (?:mot |1 )?(?:cau hat|doan loi)|tim theo (?:doan |cau )?loi|loi bai hat la)\b", key)
    topic = re.search(r"\b(?:(?:co )?loi (?:bai hat )?(?:noi ve|ke ve|viet ve|ve)|noi ve|ke ve|viet ve|chu de|(?:nhac|bai hat|ca khuc|bai|nhac viet|nhac anh) ve)\b", key)
    marker = quote or topic
    if not marker:
        return None
    tail = text[marker.end():].strip(" :,-")
    constraints = text[:marker.start()].strip()
    quoted = re.match(r'["“](.+?)["”](.*)', tail)
    if quoted:
        tail, suffix = quoted.groups()
        constraints += " " + suffix
    elif not quote:
        splits = re.finditer(r"(?:[,;]|\s)\s*(?=(?:cua |tu (?:nam )?\d{4}|sau (?:nam )?\d{4}|truoc (?:nam )?\d{4}|the loai |chi nhac |tranh |khong lay |nhac viet|tieng anh))",fold(tail))
        for split in splits:
            suffix = words(tail[split.end():])
            if suffix.startswith("cua ") and artists is not None:
                parts = suffix.split()[1:]
                if not any(" ".join(parts[:n]) in artists for n in range(1,len(parts)+1)):
                    continue
            constraints += " " + tail[split.end():]
            tail = tail[:split.start()]
            break
    if words(tail) in ("trong bai","trong bai hat"):
        tail = ""
    return dict(kind="quote" if quote else "topic", query=tail.strip(" .,?!"), filters=constraints.strip())
