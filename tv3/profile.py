"""Session-only feedback and playlist generation using the recommendation engine."""
from tv3.nlu import words


class Profile:
    def __init__(self, engine):
        self.engine = engine
        self.reset()

    def reset(self):
        self.liked, self.disliked, self.events, self.playlist = set(), set(), [], []
        self.played = set()

    def event(self, code, kind):
        code = self.engine.finder.canonical(code)
        if kind not in ("like", "dislike", "skip", "play", "complete"):
            raise ValueError("Loại tương tác không hợp lệ.")
        self.events.append(dict(track_id=code, kind=kind))
        self.events = self.events[-1000:]
        if kind == "like":
            self.liked.add(code)
            self.disliked.discard(code)
        elif kind in ("dislike", "skip"):
            self.disliked.add(code)
            self.liked.discard(code)
        elif kind in ("play", "complete"):
            self.played.add(code)

    def generate(self, seeds=(), count=10):
        if type(count) is not int or not 1 <= count <= 100:
            raise ValueError("Số bài phải từ 1 đến 100.")
        ids = list(dict.fromkeys([*(self.engine.finder.canonical(x) for x in seeds), *sorted(self.liked)]))[:3]
        if not ids:
            raise ValueError("Hãy chọn ít nhất một bài mẫu.")
        from tv3.catalog_retrieval import extend
        state = dict(status="ready", seed_ids=ids, excluded_ids=list(self.disliked | set(ids)),
                     hard_constraints={}, soft_preferences={}, similar_artists=[])
        raw, _ = self.engine.retrieve(state)
        rows = extend(raw, state, self.engine.finder, self.engine.model, max(count, 20))
        self.playlist = [r["track_id"] for r in rows[:count]]
        return rows[:count]

    def edit(self, code, add):
        code = self.engine.finder.canonical(code)
        if add and code not in self.playlist:
            self.playlist.append(code)
        elif not add and code in self.playlist:
            self.playlist.remove(code)
        return self.playlist

    def next(self, code):
        self.event(code, "play")
        state = dict(status="ready", seed_ids=[code],
                     excluded_ids=list(self.disliked | self.played | {code}),
                     hard_constraints={}, soft_preferences={}, similar_artists=[])
        _, rows = self.engine.retrieve(state)
        self.played.update(r["track_id"] for r in rows[:1])
        return rows[:1]

