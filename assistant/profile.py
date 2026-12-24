"""Session-only feedback and playlist generation using the recommendation engine."""
class Profile:
    def __init__(self, engine):
        self.engine = engine
        self.reset()

    def reset(self):
        self.liked, self.disliked, self.events, self.playlist = set(), set(), [], []
        self.played, self.skipped = set(), set()

    def event(self, code, kind):
        code = self.engine.finder.canonical(code)
        if kind not in ("like", "dislike", "skip", "play", "complete"):
            raise ValueError("Loại tương tác không hợp lệ.")
        self.events.append(dict(track_id=code, kind=kind))
        self.events = self.events[-1000:]
        if kind == "like":
            self.liked.add(code)
            self.disliked.discard(code)
            self.skipped.discard(code)
        elif kind == "dislike":
            self.disliked.add(code)
            self.liked.discard(code)
            self.skipped.discard(code)
        elif kind == "skip":
            self.skipped.add(code)
        elif kind in ("play", "complete"):
            self.played.add(code)

    def generate(self, seeds=(), count=10):
        if type(count) is not int or not 1 <= count <= 100:
            raise ValueError("Số bài phải từ 1 đến 100.")
        recent = [e["track_id"] for e in reversed(self.events)
                  if e["kind"] == "like" and e["track_id"] in self.liked]
        ids = list(dict.fromkeys([*(self.engine.finder.canonical(x) for x in seeds), *recent]))[:3]
        state = dict(status="ready", seed_ids=ids, excluded_ids=list(self.disliked | self.skipped | set(ids)),
                     hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=count)
        _, rows = self.engine.retrieve(state)
        rows = self.personalize(rows)
        self.playlist = [r["track_id"] for r in rows[:count]]
        return rows[:count]

    def personalize(self, rows):
        """Use observed session feedback as weak evidence for genre and artist affinity."""
        finder = self.engine.finder
        def data(code):
            return finder.rows[finder.lookup[code]]
        positive = [data(x) for x in self.liked]
        negative = [data(x) for x in self.disliked]
        skipped = [data(x) for x in self.skipped]
        if not positive and not negative and not skipped:
            return rows
        def similarity(a, b):
            parts = []
            for key in ("artists", "genres", "language"):
                if a[key] and b[key]:
                    parts.append(len(a[key] & b[key]) / len(a[key] | b[key]))
            return sum(parts)/len(parts) if parts else 0
        def affinity(row):
            item = data(row["track_id"])
            pos = max((similarity(item, p) for p in positive), default=0)
            neg = max((similarity(item, n) for n in negative), default=0)
            weak = max((similarity(item, n) for n in skipped), default=0)
            return pos - neg - .25 * weak
        # Keep retrieval order as evidence when feedback is sparse.
        size = max(1, len(rows)-1)
        return [r for _, r in sorted(enumerate(rows),
            key=lambda pair: .65*(1-pair[0]/size) + .35*affinity(pair[1]), reverse=True)]

    def edit(self, code, add):
        code = self.engine.finder.canonical(code)
        if add and code not in self.playlist:
            self.playlist.append(code)
        elif not add and code in self.playlist:
            self.playlist.remove(code)
        return self.playlist

    def next(self, code):
        code = self.engine.finder.canonical(code)
        self.event(code, "play")
        state = dict(status="ready", seed_ids=[code],
                     excluded_ids=list(self.disliked | self.skipped | self.played | {code}),
                     hard_constraints={}, soft_preferences={}, similar_artists=[])
        _, rows = self.engine.retrieve(state)
        rows = self.personalize(rows)
        self.played.update(r["track_id"] for r in rows[:1])
        return rows[:1]

