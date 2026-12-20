"""One shared M6 engine. Create a new conversation for each listener."""
from time import perf_counter
from tv3.rerank import ollama, rerank
from threadpoolctl import threadpool_limits
from tv2.recommender import MusicRecommender
from tv3.conversation import Conversation
from tv3.seeds import SeedFinder, matches


def shortlist(candidates, state, finder):
    seen = set(state["excluded_ids"]) | set(state["seed_ids"])
    result = []
    for row in candidates:
        code = finder.canonical(row["track_id"])
        if code in seen or code != row["track_id"]:
            continue
        seen.add(code)
        if matches(finder.rows[finder.lookup[code]], state["hard_constraints"]):
            result.append(row)
        if len(result) == 20:
            break
    return result


class MusicEngine:
    def __init__(self):
        self.finder = SeedFinder()
        self.model = MusicRecommender()

    def session(self):
        return Conversation(self.finder)

    def retrieve(self, state):
        if state["status"] != "ready" or not state["seed_ids"]:
            return [], []
        with threadpool_limits(limits=1, user_api="blas"):
            rows = self.model.suggest(state["seed_ids"], top_k=100, explain=True)
        return rows, shortlist(rows, state, self.finder)

    def reply(self, session, text, *, generate=ollama, trace=None):
        """Return one JSON-compatible turn. Pass generate=None for M7."""
        start = perf_counter()
        state = session.turn(text)
        result = dict(**state, version_label=self.model.version_label, items=[],
                      mode="dialogue", fallback=None)
        if state["status"] != "ready":
            return result
        raw, pool = self.retrieve(state)
        before = perf_counter()
        ranked, reason = rerank(pool, state, generate)
        end = perf_counter()
        if trace is not None:
            trace.update(m6=[r["track_id"] for r in raw], pool=[r["track_id"] for r in pool],
                         retrieval_ms=round((before-start)*1000, 2),
                         rerank_ms=round((end-before)*1000, 2))
        result["mode"] = "M8" if not reason else "M7"
        result["fallback"] = reason
        result["items"] = [self.explain(row, i, state) for i, row in enumerate(ranked[:10], 1)]
        if len(ranked) < 10:
            result["status"] = "shortfall"
            result["message"] = f"Chỉ tìm được {len(ranked)} bài trong nhóm ứng viên. Bạn muốn nới điều kiện nào?"
        session.record([r["track_id"] for r in result["items"]])
        return result

    def explain(self, row, position, state):
        data = self.finder.rows[self.finder.lookup[row["track_id"]]]
        hard = state["hard_constraints"]
        facts = []
        if hard.get("language") or hard.get("exclude_language"):
            facts.append("Ngôn ngữ theo dữ liệu V6 là " + ("tiếng Việt" if "vi" in data["language"] else "tiếng Anh"))
        if hard.get("genres") or hard.get("exclude_genres"):
            facts.append("Nhãn trên Zing gồm " + ", ".join(row["genre"]))
        if hard.get("artists") or hard.get("exclude_artists"):
            facts.append("Nghệ sĩ được ghi nhận là " + row["artist"])
        if any(k in hard for k in ("year_min", "year_max", "exclude_year_ranges")):
            facts.append(f"Năm công bố trên Zing là {data['year']}")
        return {**row, "rank_tv2": row["rank"], "rank_tv3": position,
                "reason_tv3": ". ".join(facts) + "." if facts else None}
