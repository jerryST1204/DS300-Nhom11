"""One in-memory conversation per user. Share only the read-only SeedFinder."""
from copy import deepcopy
import re

from assistant.nlu import words


def merge(previous, incoming, replace):
    result = deepcopy(previous)
    for key, value in incoming.items():
        if replace:
            if key in ("year_min", "year_max"):
                for field in ("year_min", "year_max", "exclude_year_ranges"):
                    if field not in incoming:
                        result.pop(field, None)
            elif not key.startswith("exclude_"):
                opposite = "exclude_" + key
                if opposite in result:
                    result[opposite] = [v for v in result[opposite] if v not in value]
        if key.startswith("exclude_") or (key in ("mood", "context") and not replace):
            result[key] = result.get(key, []) + [v for v in value if v not in result.get(key, [])]
        else:
            result[key] = value
    return result


class Conversation:
    def __init__(self, finder):
        self.finder = finder
        self.reset()

    def reset(self):
        self.hard, self.soft = {}, {}
        self.similar, self.seeds, self.pending, self.last = [], [], [], []
        self.seen, self.liked, self.blocked = set(), set(), set()
        self.quantity = 10
        self.lyrics = None
        self.history = []
        self.category = False

    def output(self, status, message=""):
        return deepcopy(dict(status=status, message=message, seed_ids=self.seeds,
            hard_constraints=self.hard, soft_preferences=self.soft, similar_artists=self.similar,
            choices=self.pending, quantity=self.quantity, liked_ids=sorted(self.liked),
            excluded_ids=sorted(self.seen | self.blocked | set(self.seeds))))

    def record(self, codes):
        """Called only after recommendations have actually been shown."""
        if not isinstance(codes, (list, tuple)):
            raise TypeError("Cần danh sách ID.")
        ids = [self.finder.canonical(code) for code in codes]
        if len(set(ids)) != len(ids) or set(ids) & (self.seen | self.blocked | set(self.seeds)):
            raise ValueError("Danh sách chứa bài lặp, bị chặn hoặc bài mẫu.")
        self.last = ids
        self.seen.update(ids)

    def turn(self, text, *, parsed=None):
        key = words(text) if isinstance(text, str) else ""
        if re.fullmatch(r"(?:hoan tac|quay lai|undo)(?: mot buoc)?", key):
            if not self.history:
                return self.output("clarify", "Chưa có thao tác để hoàn tác.")
            snapshot = self.history.pop()
            self.__dict__.update(snapshot)
            return self.output("feedback", "Đã hoàn tác lượt trước.")
        snapshot = {k: deepcopy(v) for k, v in self.__dict__.items() if k not in ("finder", "history")}
        result = self._turn(text, parsed)
        if result["status"] not in ("clarify", "confirm", "reset"):
            self.history.append(snapshot)
            self.history = self.history[-20:]
        return result

    def _turn(self, text, parsed=None):
        q = self.finder.parse(text) if parsed is None else parsed
        key = words(text)
        ctl = q.get("controls", {})
        if q.get("unsupported"):
            return self.output("clarify", q["unsupported"])
        if q["intent"] == "block_track":
            titles = set(ctl["blocked_titles"])
            from assistant.nlu import fold
            ids = {r["track_id"] for r in self.finder.rows if fold(r["title"]) in titles or words(r["title"]) in titles}
            if not ids:
                return self.output("clarify", "Không tìm thấy bài cần chặn.")
            self.blocked.update(ids)
            self.seeds = [x for x in self.seeds if x not in ids]
            return self.output("feedback", "Đã chặn bài hát.")
        if q["intent"] == "reset":
            self.reset()
            return self.output("reset")
        choice = re.fullmatch(r"(?:chon )?(?:bai )?(?:so |thu )?(\d+|dau|cuoi)", key)
        if choice and self.pending and (len(key) == 1 or " " in key):
            index = position(choice[1], len(self.pending))
            if index is None:
                return self.output("clarify", "Hãy chọn một số trong danh sách bài mẫu.")
            self.seeds = [self.pending[index]["track_id"]]
            self.pending = []
            return self.output("ready")

        feedback = re.fullmatch(r"(khong thich|bo qua|bo|thich|luu) bai(?: (?:thu |so )?(\d+|dau|cuoi|nay))?", key)
        if feedback:
            index = position(feedback[2], len(self.last))
            if index is None:
                return self.output("clarify", "Bạn muốn chọn bài số mấy trong kết quả vừa rồi?")
            code = self.last[index]
            if feedback[1] in ("thich", "luu"):
                self.liked.add(code)
                self.blocked.discard(code)
                self.seeds = [code] + [c for c in self.seeds if c != code][:2]
            else:
                self.blocked.add(code)
                self.liked.discard(code)
                self.seeds = [c for c in self.seeds if c != code]
            return self.output("feedback")

        if q["conflicts"]:
            if "Không xác minh được nghệ sĩ của bài mẫu." in q["conflicts"]:
                return self.output("clarify", "Chưa tìm thấy bản khớp cả tên bài và nghệ sĩ trong danh mục. Bạn kiểm tra lại tên bài hoặc chọn bản khác nhé.")
            return self.output("clarify", "Điều kiện mâu thuẫn. Bạn muốn giữ điều kiện nào?")
        replace = bool(re.search(r"\b(doi sang|thay bang|chuyen sang)\b", key))
        # The artist qualifying a title identifies the seed, not every future recommendation.
        filters = q["hard_constraints"].copy()
        artist = q.get("seed_artists") or (filters.pop("artists", None) if q["titles"] else None)
        previous = deepcopy(self.hard)
        for field in ctl.get("remove_fields", []):
            previous.pop(field, None)
        if re.search(r"\b(?:viet|anh) hoac (?:nhac )?(?:viet|anh) deu duoc\b", key):
            previous["language"] = ["vi", "en"]
            previous.pop("exclude_language", None)
            filters.pop("language", None)
            filters.pop("exclude_language", None)
        if ctl.get("remove"):
            # "Không cần X nữa" removes X from the session without excluding X.
            for field, values in list(filters.items()):
                target = field.removeprefix("exclude_")
                if isinstance(values, list):
                    for name in (target, "exclude_" + target):
                        if name in previous:
                            previous[name] = [v for v in previous[name] if v not in values]
                filters.pop(field)
        elif re.search(r"\b(?:khong nghe|khong thich|tranh|loai bo) .+ nua\b", key):
            for field, values in filters.items():
                if field.startswith("exclude_") and isinstance(values, list):
                    target = field.removeprefix("exclude_")
                    if target in previous:
                        previous[target] = [v for v in previous[target] if v not in values]
        if ctl.get("allow"):
            for k, values in filters.items():
                opposite = "exclude_" + k
                previous[opposite] = [v for v in previous.get(opposite, []) if v not in values]
            filters = {}
        if ctl.get("add"):
            for k, values in filters.items():
                if isinstance(values, list):
                    filters[k] = list(dict.fromkeys(previous.get(k, []) + values))
        hard = merge(previous, filters, replace)
        soft = merge(self.soft, q["soft_preferences"], replace)
        for k in ("mood", "context"):
            if "exclude_" + k in q["soft_preferences"]:
                soft[k] = [v for v in soft.get(k, []) if v not in soft["exclude_" + k]]
        similar = q["similar_artists"] or self.similar
        if (hard.get("year_min", 0) > hard.get("year_max", 9999) or
                any(set(hard.get(k, [])) & set(hard.get("exclude_" + k, []))
                    for k in ("artists", "genres", "language"))):
            return self.output("clarify", "Yêu cầu mới xung đột với điều kiện đang giữ.")
        if q.get("lyrics"):
            self.lyrics = q["lyrics"]
            self.hard, self.soft, self.pending = hard, soft, []
            self.category = True
            self.quantity = ctl.get("quantity") or self.quantity
            return self.output("ready")
        explicit = q.get("seed_id") or q["titles"]
        if not explicit and q["intent"] == "clarify" and not ((self.seeds or self.category) and ctl.get("quantity")):
            return self.output("clarify", "Bạn có thể nói rõ tên bài hoặc nghệ sĩ không?")
        if (not explicit and not self.seeds and not hard and not similar
                and set(soft) == {"mood"} and not re.search(r"\b(nhac|nghe|bai|goi y)\b", key)):
            self.soft = soft
            return self.output("clarify", "Bạn muốn nghe thể loại hoặc nghệ sĩ nào?")
        if q["intent"] == "more" and not self.seeds and not self.category:
            if self.pending:
                return self.output("confirm", "Bạn chọn bài mẫu nào?")
            return self.output("clarify", "Bạn muốn dùng bài nào làm mẫu?")
        if not explicit and not self.seeds and (hard or soft or similar) and re.search(r"\b(?:goi y|phat|tao playlist)\b", key):
            self.hard, self.soft, self.similar = hard, soft, similar
            self.category = True
            if ctl.get("quantity") is not None:
                self.quantity = ctl["quantity"]
            return self.output("ready")
        if explicit or (not self.seeds and not self.category) or q["similar_artists"]:
            query = dict(q, hard_constraints=({"artists": artist} if artist else {}) if explicit else hard,
                         soft_preferences=soft, similar_artists=similar)
            result = self.finder.find(query, self.blocked if explicit else self.blocked | self.seen)
            if result["status"] == "clarify":
                return self.output("clarify", "Bạn hãy chọn bài mẫu khác hoặc bổ sung thông tin.")
            self.seeds, self.pending = result["seed_ids"], result["choices"]
        if explicit or q["similar_artists"]:
            self.lyrics = None
            self.category = False
        if ctl.get("quantity") is not None:
            self.quantity = ctl["quantity"]
        self.hard, self.soft, self.similar = hard, soft, similar
        if self.pending:
            return self.output("confirm", "Bạn chọn bài nào để làm mẫu?")
        return self.output("ready")


def position(token, size):
    if token in (None, "nay"):
        return 0 if size == 1 else None
    n = 1 if token == "dau" else size if token == "cuoi" else int(token)
    return n - 1 if 1 <= n <= size else None
