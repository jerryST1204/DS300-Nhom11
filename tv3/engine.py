"""One shared M6 engine. Create a new conversation for each listener."""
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
