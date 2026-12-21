"""One shared M6 engine. Create a new conversation for each listener."""
from time import perf_counter
from tv3.rerank import ollama, rerank
from tv3.scoring import MODELS, blend, request_scores, score_pool
from threadpoolctl import threadpool_limits
from tv2.recommender import MusicRecommender
from tv3.conversation import Conversation
from tv3.seeds import SeedFinder, matches
from tv3.catalog_retrieval import extend, cold_start, fuse_channels


def route(state, enabled):
    """Use the optional LLM only for requests with semantic preferences."""
    if not enabled:
        return "disabled"
    if state.get("soft_preferences") or state.get("similar_artists"):
        return "semantic_preferences"
    return "simple_query"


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
    def __init__(self, *, score_model=None, alpha=.5, adaptive=False, hybrid=False, contextual=False):
        if score_model is not None and score_model not in MODELS:
            raise ValueError("Unsupported local scoring model")
        if hybrid and score_model is not None:
            raise ValueError("M9 chỉ hỗ trợ thứ hạng M6. Tắt hybrid để dùng M9.")
        if contextual and (hybrid or score_model is not None):
            raise ValueError("M10 dùng ứng viên M6. Tắt hybrid và M9.")
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be in [0,1]")
        self.score_model = score_model
        self.alpha = alpha
        self.adaptive = adaptive
        self.hybrid = hybrid
        self.contextual = contextual
        self.finder = SeedFinder()
        self.model = MusicRecommender()

    def session(self):
        return Conversation(self.finder)

    def hybrid_retrieve(self, state, query, *, semantic=False, metadata=True, preferences=True):
        """Fuse TV2 source ranks and a separate metadata channel without changing TV2."""
        raw, pool = self.retrieve(state)
        channels = {"m6": [r["track_id"] for r in raw]}
        source_ranks = {}
        for row in raw:
            for source, rank in row.get("evidence", {}).get("source_ranks", {}).items():
                source_ranks.setdefault(source, []).append((rank, row["track_id"]))
        for source, ranks in source_ranks.items():
            channels[source] = [code for _, code in sorted(ranks)]
        if metadata:
            channels["metadata"] = [r["track_id"] for r in cold_start(
                state, self.finder, self.model, 20)] if (
                    state["hard_constraints"] or state["soft_preferences"] or state.get("similar_artists")) else []
        fallback = None
        if semantic:
            from tv3.semantic import semantic_rank
            try:
                candidates = list(dict.fromkeys(code for ids in channels.values() for code in ids))[:128]
                channels["semantic"] = semantic_rank(self.finder, candidates, query)[:20]
            except (OSError, ValueError, KeyError):
                fallback = "semantic_unavailable"
        scoring_state = state if preferences else dict(state, soft_preferences={}, similar_artists=[])
        rows = fuse_channels(channels, scoring_state, self.finder, self.model,
                             max(20, state.get("quantity", 10)))
        return rows, channels, fallback

    def retrieve(self, state):
        if state["status"] != "ready":
            return [], []
        if not state["seed_ids"]:
            return [], cold_start(state, self.finder, self.model, max(20, state.get("quantity", 10)))
        with threadpool_limits(limits=1, user_api="blas"):
            rows = self.model.suggest(state["seed_ids"], top_k=100, explain=True)
        return rows, extend(rows, state, self.finder, self.model, max(20, state.get("quantity", 10)))

    def reply(self, session, text, *, generate=ollama, trace=None, semantic=False):
        """Return one JSON-compatible turn. Pass generate=None for M7."""
        if trace is not None:
            trace.clear()
        start = perf_counter()
        had_context = bool(session.seeds or session.category or session.pending or session.hard or session.soft)
        state = session.turn(text)
        # A category request can start a session without requiring a seed choice.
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
        result = dict(**state, version_label=self.model.version_label, items=[],
                      mode="dialogue", fallback=None)
        if state["status"] != "ready":
            return result
        channels = None
        semantic_error = None
        if self.hybrid and state["seed_ids"]:
            pool, channels, semantic_error = self.hybrid_retrieve(state, text, semantic=semantic)
            raw = [{"track_id": code} for code in channels["m6"]]
        else:
            raw, pool = self.retrieve(state)
        # The rerankers accept at most 20 candidates. Larger requests use M7.
        rerankable = len(pool) <= 20
        before = perf_counter()
        scores = None
        llm_trace = {}
        def logged_generate(prompt, n):
            llm_trace.update(model="qwen2.5:3b", prompt=prompt)
            response = generate(prompt, n)
            try:
                import json
                llm_trace["response"] = json.loads(response)
            except (ValueError, TypeError):
                llm_trace["response"] = "invalid_json"
            return response
        use_llm = generate is not None and (not self.adaptive or
                   route(state, True) == "semantic_preferences")
        if self.hybrid and state["seed_ids"] and not use_llm:
            ranked, reason = pool, "hybrid"
        elif not state["seed_ids"]:
            ranked, reason = pool, "cold_start"
        elif not rerankable:
            ranked, reason = pool, "rerank_limit"
        elif self.hybrid:
            # M9 expects original M6 ranks; fusion has its own evidence.
            ranked, reason = rerank(pool[:20], state, logged_generate if trace is not None else generate)
            ranked += pool[20:]
        elif any(r.get("candidate_source") == "catalog" for r in pool):
            ranked, reason = pool, "catalog_fallback"
        elif self.adaptive and route(state, generate is not None) == "simple_query":
            ranked, reason = pool, "simple_query"
        elif self.contextual:
            from tv3.context_rerank import contextual_rerank
            seeds = [self.model.metadata(code) for code in state["seed_ids"]]
            ranked, reason = contextual_rerank(pool, state, seeds,
                logged_generate if trace is not None and generate is not None else generate)
        elif self.score_model is None:
            ranked, reason = rerank(pool, state, logged_generate if trace is not None and generate is not None else generate)
        elif self.alpha == 1 or generate is None:
            ranked, reason = pool, "disabled"
        else:
            seeds = [self.model.metadata(code) for code in state["seed_ids"]]
            def logged_scores(prompt, n, model):
                llm_trace.update(model=model, prompt=prompt)
                response = (request_scores if generate is ollama else generate)(prompt, n, model)
                try:
                    import json
                    llm_trace["response"] = json.loads(response)
                except (ValueError, TypeError):
                    llm_trace["response"] = "invalid_json"
                return response
            scores, reason = score_pool(pool, state, seeds, self.score_model,
                                        logged_scores if trace is not None else
                                        request_scores if generate is ollama else generate)
            positions = blend([r["rank"] for r in pool], scores, self.alpha)
            ranked = [pool[i] for i in positions]
            result.update(score_model=self.score_model, alpha=self.alpha)
        end = perf_counter()
        if trace is not None:
            trace.update(m6=[r["track_id"] for r in raw], pool=[r["track_id"] for r in pool],
                         entities=dict(seed_ids=state["seed_ids"], similar_artists=state.get("similar_artists", [])),
                         session_state=dict(category=session.category, seen_count=len(session.seen),
                                            liked_ids=state["liked_ids"], excluded_ids=state["excluded_ids"]),
                         hard_constraints=state["hard_constraints"], soft_preferences=state["soft_preferences"],
                         candidate_count=len(pool), semantic_expansion=dict(enabled=bool(semantic), fallback=semantic_error),
                         candidates=[dict(id=r["track_id"], source=r.get("candidate_source"),
                             rank=r.get("rank"), preference=r.get("preference_score"),
                             score=r.get("score"), channels=r.get("evidence", {}).get("channel_ranks"),
                             evidence=r.get("preference_evidence")) for r in pool],
                         filtered_out=[dict(id=r["track_id"], reason="excluded" if r["track_id"] in state["excluded_ids"]
                             else "hard_constraints") for r in raw if r["track_id"] not in {p["track_id"] for p in pool}],
                         intent=state["status"], excluded_ids=state["excluded_ids"],
                         retrieval_ms=round((before-start)*1000, 2),
                         rerank_ms=round((end-before)*1000, 2))
            if channels is not None:
                trace.update(channels=channels, semantic_fallback=semantic_error)
            trace.update(llm=llm_trace, route=route(state, generate is not None))
        if trace is not None and scores is not None:
            trace["scores"] = scores
        result["mode"] = ("TV3-hybrid" if self.hybrid and state["seed_ids"] and reason
                          else "M10" if self.contextual and not reason
                          else "M7" if reason else ("M9" if scores is not None else "M8"))
        result["fallback"] = reason
        quantity = state.get("quantity", 10)
        result["items"] = [self.explain(row, i, state) for i, row in enumerate(ranked[:quantity], 1)]
        if len(ranked) < quantity:
            result["status"] = "shortfall"
            result["message"] = f"Chỉ tìm được {len(ranked)} bài trong nhóm ứng viên. Bạn muốn nới điều kiện nào?"
        session.record([r["track_id"] for r in result["items"]])
        if trace is not None:
            trace["final"] = [r["track_id"] for r in result["items"]]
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
