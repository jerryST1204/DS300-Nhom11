"""Resolve V6 seeds, keeping weak mood evidence separate from hard filters."""
import csv
import re
from collections import defaultdict
from difflib import get_close_matches
from heapq import nlargest

from load_data import BASE, load_split, song_index
from music_conversation.nlu import MusicNLU, TRACKS, words, fold
from music_conversation.controls import controls, version_matches

GENRES = {"v pop": {"vpop", "pop"}, "pop pop ballad": {"pop", "ballad"},
          "rap hip hop": {"rap"}, "nhac tru tinh": {"tru_tinh"},
          "nhac dan ca que huong": {"dan_ca"}, "r b": {"rnb"}, "r b soul": {"rnb"},
          "hoa tau": {"instrumental"}, "nhac khong loi": {"instrumental"},
          "electronic dance": {"dance"}}
MOOD = {"buồn": "sad", "thư giãn": "relaxing", "năng động": "energetic",
        "hoài niệm": "nostalgic", "vui": "happy"}
EXPAND = {"study": "relaxing", "work": "relaxing", "sleep": "relaxing",
          "gentle": "relaxing", "exercise": "energetic"}


def genres(raw):
    result = set()
    for part in raw.split("|"):
        name = words(part).removesuffix(" viet")
        if name:
            result.update(GENRES.get(name, {name}))
    return result


def matches(row, filters):
    for version in filters.get("exclude_versions", []):
        if version_matches(row["title"], version):
            return False
    for key in ("language", "genres", "artists"):
        allow, deny = filters.get(key), filters.get("exclude_" + key)
        if allow or deny:
            actual = row[key]
            if key == "artists":
                allow = {words(s) for s in allow or ()}
                deny = {words(s) for s in deny or ()}
            if not actual or (allow and actual.isdisjoint(allow)) or (deny and not actual.isdisjoint(deny)):
                return False
    if any(k in filters for k in ("year_min", "year_max", "exclude_year_ranges")):
        y = row["year"]
        if not y or not filters.get("year_min", 0) <= y <= filters.get("year_max", 9999):
            return False
        if any((a or 0) <= y <= (b or 9999) for a, b in filters.get("exclude_year_ranges", [])):
            return False
    return True


class SeedFinder:
    def __init__(self):
        self.nlu = MusicNLU()
        with TRACKS.open(encoding="utf-8-sig", newline="") as f:
            tracks = list(csv.DictReader(f))
        self.lookup = song_index(tracks)
        support = load_split()[0]["train"].getnnz(axis=0)
        with (BASE.parent / "reports/review/mood_pilot.csv").open(encoding="utf-8-sig") as f:
            pilot = {r["track_id"]: MOOD[r["weak_mood"]] for r in csv.DictReader(f)}
        self.rows, self.by_title = [], defaultdict(list)
        for i, t in enumerate(tracks):
            code = t["track_id"]
            self.by_title[words(t["title"])].append(i)
            self.rows.append(dict(track_id=code, title=t["title"], artist=t["artist"],
                language={t["language"]} if t["language"] in {"vi", "en"} else set(),
                artists={words(a) for a in t["artist"].split(", ") if words(a)},
                genres=genres(t["genre"]), year=int(t["release_year"] or 0),
                mood=pilot.get(code), support=int(support[i])))

    def canonical(self, code):
        if not isinstance(code, str) or code not in self.lookup:
            raise ValueError("Mã bài hát không thuộc V6.")
        return self.rows[self.lookup[code]]["track_id"]

    def title_indices(self, title):
        key = words(title)
        if key in self.by_title:
            return self.by_title[key]
        # Some catalog entries prefix the artist to the title.
        return [i for name, indices in self.by_title.items() if name.endswith(" " + key)
                for i in indices]

    def parse(self, text):
        ctl = controls(text)
        q = self.nlu.parse(text)
        q["controls"] = ctl
        normalized = words(text)
        if q["titles"] and "cua" in normalized.split():
            artists = q["hard_constraints"].pop("artists", [])
            q["seed_artists"] = artists
        # Language adjectives may follow a genre, e.g. "nhạc rap Việt".
        genre_language = re.search(r"\bnhac (?:rap|hip hop|rock|jazz|pop|indie|bolero|ballad|edm) (viet|anh)\b", normalized)
        if genre_language:
            language = "vi" if genre_language[1] == "viet" else "en"
            if language not in q["hard_constraints"].get("language", []):
                q["hard_constraints"].setdefault("language", []).append(language)
        if ctl.get("quantity") and re.fullmatch(r"(?:chi|lay|cho|goi y|them|tao playlist) \d+ (?:bai|ca khuc)", normalized):
            q.update(intent="update", titles=[])
        if re.search(r"\b(?:ca si|nghe si) (?:nu|nam)\b", normalized):
            q["conflicts"].append("Dữ liệu chưa có giới tính nghệ sĩ để xác minh.")
        # A named artist after a song title must actually perform that title.
        if q["titles"]:
            qualifier = re.search(r"\bcua (.+?)(?:[,;!?]|$)", fold(text))
            if qualifier:
                artist = words(re.split(r"\b(?:chi|khong|uu tien|sau|truoc)\b", qualifier[1])[0])
                options = self.nlu.artists.get(artist)
                if not options or not any(artist in self.rows[i]["artists"]
                        for title in q["titles"] for i in self.title_indices(title)):
                    q["conflicts"].append("Không xác minh được nghệ sĩ của bài mẫu.")
        if ctl["error"]:
            q["conflicts"].append(ctl["error"])
        if ctl["versions"]:
            q["hard_constraints"]["exclude_versions"] = ctl["versions"]
            if "acoustic" in ctl["versions"]:
                q["hard_constraints"]["exclude_genres"] = [
                    g for g in q["hard_constraints"].get("exclude_genres", []) if g != "acoustic"]
        if ctl.get("instrumental"):
            q["hard_constraints"]["genres"] = ["instrumental"]
        if ctl["blocked_titles"]:
            q.update(intent="block_track", titles=[], hard_constraints={}, soft_preferences={})
        raw = text.strip()
        if raw in self.lookup:
            q.update(intent="recommend", seed_id=self.canonical(raw), titles=[],
                     hard_constraints={}, soft_preferences={}, similar_artists=[], conflicts=[])
            return q
        if q["intent"] == "block_track":
            return q
        if q["titles"] or q["intent"] not in ("recommend", "clarify") or q["conflicts"]:
            return q
        if q["hard_constraints"] or q["similar_artists"] or q["soft_preferences"].get("context"):
            return q
        key = words(raw)
        # A title and artist written without "của" may share words with genres.
        for cut in range(len(key.split())-1, 0, -1):
            name, artist = " ".join(key.split()[:cut]), " ".join(key.split()[cut:])
            if name in self.by_title and artist in self.nlu.artists and any(
                    artist in self.rows[i]["artists"] for i in self.by_title[name]):
                q.update(titles=[name], intent="recommend", hard_constraints={
                    "artists": sorted(self.nlu.artists[artist])}, soft_preferences={})
                return q
        if q["intent"] == "clarify" and key and not re.fullmatch(r"[A-Z0-9_]{8,}", raw):
            q["titles"] = [re.sub(r"^(?:bai hat |bai |ca khuc )", "", key)]
        return q

    def find(self, q, blocked=()):
        if q["conflicts"]:
            return {"status": "clarify", "choices": [], "seed_ids": []}
        if q.get("seed_id"):
            code = self.canonical(q["seed_id"])
            if code not in blocked:
                return {"status": "ready", "choices": [], "seed_ids": [code]}
            return {"status": "clarify", "choices": [], "seed_ids": []}
        hard, soft = q["hard_constraints"], q["soft_preferences"]
        if q.get("seed_artists"):
            hard = dict(hard, artists=q["seed_artists"])
        requested = set(map(words, q["titles"]))
        exact = requested.intersection(self.by_title)
        similar = set(map(words, q["similar_artists"]))
        moods = set(soft.get("mood", []))
        moods.update(EXPAND[x] for x in [*moods, *soft.get("context", [])] if x in EXPAND)
        moods.difference_update(soft.get("exclude_mood", []))
        qualified = set()
        if requested:
            qualified = {i for key in requested for i in self.title_indices(key)}
            names = exact or {s for key in requested if 5 <= len(key) <= 100
                              for s in get_close_matches(key, self.by_title, n=3, cutoff=.86)}
            pool = (self.rows[i] for i in sorted(qualified or
                    {i for name in names for i in self.by_title[name]}))
        elif hard or similar or moods or soft.get("genres") or soft.get("artists") or soft.get("language"):
            pool = self.rows
        else:
            pool = ()
        def rank(r):
            return (bool(similar & r["artists"]), r["mood"] in soft.get("mood", []), r["mood"] in moods,
                    matches(r, soft), r["support"])

        def eligible(r):
            if r["track_id"] in blocked or not matches(r, hard):
                return False
            if requested:
                return True
            if similar and similar.isdisjoint(r["artists"]):
                return False
            if not hard and not similar:
                return r["mood"] in moods if moods else matches(r, soft)
            return True

        top = nlargest(3, (r for r in pool if eligible(r)), key=rank)
        if qualified and len(top) == 1:
            return {"status": "ready", "seed_ids": [top[0]["track_id"]], "choices": []}
        return {"status": "confirm" if top else "clarify", "seed_ids": [],
                "choices": [{k: r[k] for k in ("track_id", "title", "artist")} for r in top]}
