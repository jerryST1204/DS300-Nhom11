"""Điều phối khuyến nghị theo quy tắc và quản lý một lượt hội thoại."""
from time import perf_counter

from threadpoolctl import threadpool_limits

from music_recommendation.recommender import MusicRecommender
from music_conversation.catalog_retrieval import cold_start, extend
from music_conversation.conversation import Conversation
from music_conversation.seeds import SeedFinder


class MusicEngine:
    def __init__(self):
        self.finder = SeedFinder()
        self.model = MusicRecommender()

    def session(self):
        return Conversation(self.finder)

    def retrieve(self, state):
        if state["status"] != "ready":
            return [], []
        limit = max(20, state.get("quantity", 10))
        if not state["seed_ids"]:
            return [], cold_start(state, self.finder, self.model, limit)
        with threadpool_limits(limits=1, user_api="blas"):
            rows = self.model.suggest(state["seed_ids"], top_k=100, explain=True)
        return rows, extend(rows, state, self.finder, self.model, limit)

    def reply(self, session, text, *, trace=None):
        if trace is not None:
            trace.clear()
        start = perf_counter()
        had_context = bool(session.seeds or session.category or session.pending or session.hard or session.soft)
        state = session.turn(text)
        if not had_context and state["status"] in ("confirm", "clarify") and not state["seed_ids"] and not session.category:
            parsed = self.finder.parse(text)
            if not parsed["conflicts"] and not parsed["titles"] and not parsed["similar_artists"] and (
                    parsed["hard_constraints"] or parsed["soft_preferences"]):
                session.hard = parsed["hard_constraints"]
                session.soft = parsed["soft_preferences"]
                session.quantity = parsed["controls"].get("quantity") or session.quantity
                session.pending = []
                session.category = True
                state = session.output("ready")
        result = dict(**state, items=[], mode="rule_based", fallback=None)
        if state["status"] != "ready":
            return result
        raw, pool = self.retrieve(state)
        quantity = state.get("quantity", 10)
        result["items"] = [self.explain(row, i, state) for i, row in enumerate(pool[:quantity], 1)]
        if len(pool) < quantity:
            result["status"] = "shortfall"
            result["message"] = f"Chỉ tìm được {len(pool)} bài trong nhóm ứng viên. Bạn muốn nới điều kiện nào?"
        session.record([r["track_id"] for r in result["items"]])
        if trace is not None:
            trace.update(retrieved=[r["track_id"] for r in raw],
                         candidates=[dict(id=r["track_id"], source=r.get("candidate_source"),
                             rank=r.get("rank"), preference=r.get("preference_score"),
                             evidence=r.get("preference_evidence")) for r in pool],
                         seed_ids=state["seed_ids"], hard_constraints=state["hard_constraints"],
                         soft_preferences=state["soft_preferences"], excluded_ids=state["excluded_ids"],
                         final=[r["track_id"] for r in result["items"]],
                         elapsed_ms=round((perf_counter()-start)*1000, 2))
        return result

    def explain(self, row, position, state):
        data = self.finder.rows[self.finder.lookup[row["track_id"]]]
        hard = state["hard_constraints"]
        facts = []
        if hard.get("language") or hard.get("exclude_language"):
            facts.append("Ngôn ngữ theo dữ liệu là " + ("tiếng Việt" if "vi" in data["language"] else "tiếng Anh"))
        if hard.get("genres") or hard.get("exclude_genres"):
            facts.append("Nhãn trên Zing gồm " + ", ".join(row["genre"]))
        if hard.get("artists") or hard.get("exclude_artists"):
            facts.append("Nghệ sĩ được ghi nhận là " + row["artist"])
        if any(k in hard for k in ("year_min", "year_max", "exclude_year_ranges")):
            facts.append(f"Năm công bố trên Zing là {data['year']}")
        source = "combined" if row.get("candidate_source") == "m6" else row.get("candidate_source")
        return {**row, "candidate_source": source, "rank_original": row["rank"], "rank_final": position,
                "constraint_reason": ". ".join(facts) + "." if facts else None}
