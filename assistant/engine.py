"""One shared M6 engine. Create a new conversation for each listener."""
from time import perf_counter
from assistant.rerank import ACTIVE_MODEL, ollama, rerank
from assistant.scoring import MODELS, blend, request_scores, score_pool
from threadpoolctl import threadpool_limits
from recommendation.recommender import MusicRecommender
from assistant.conversation import Conversation
from assistant.seeds import SeedFinder, matches
from assistant.catalog_retrieval import extend, cold_start, fuse_channels, diversify_artists


from assistant.nlu import lyrics_request, words


def shortfall_message(count, state, finder):
    hard = state['hard_constraints']
    labels = {'vi':'tiếng Việt', 'en':'tiếng Anh', 'tru_tinh':'trữ tình',
              'indie':'Indie', 'rap':'Rap', 'vpop':'V-Pop', 'instrumental':'không lời'}
    parts = []
    for key in ('language','genres','artists','exclude_language','exclude_genres','exclude_artists','exclude_versions'):
        if hard.get(key):
            values = ' hoặc '.join(labels.get(x,x) for x in hard[key])
            parts.append(('loại ' if key.startswith('exclude_') else '') + values)
    if hard.get('year_min'):
        parts.append(f"từ năm {hard['year_min']}")
    if hard.get('year_max'):
        parts.append(f"đến năm {hard['year_max']}")
    for lo,hi in hard.get('exclude_year_ranges',[]):
        parts.append(f"loại giai đoạn {lo or 'đầu kỳ'}–{hi or 'hiện tại'}")
    context = ', '.join(parts) or 'chưa nghe trong phiên'
    genres = hard.get('genres')
    if genres and not any(set(genres).intersection(x['genres']) for x in finder.rows):
        return f"Danh mục chưa có nhãn thể loại {', '.join(labels.get(g,g) for g in genres)}. Bạn muốn đổi thể loại hay bỏ điều kiện này?"
    return f"Chỉ tìm được {count}/{state.get('quantity',10)} bài chưa hiển thị phù hợp với các điều kiện ({context}). Bạn muốn nới điều kiện nào?"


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
    def __init__(self, *, score_model=None, alpha=.5, adaptive=False, hybrid=False, contextual=False, legacy=False):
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
        self.model = MusicRecommender(legacy=legacy)
        self.finder = SeedFinder(self.model.catalog if self.model.multimodal_config else None)

    def session(self):
        return Conversation(self.finder)

    def hybrid_retrieve(self, state, query, *, semantic=False, metadata=True, preferences=True):
        """Fuse RECOMMENDATION source ranks and a separate metadata channel without changing RECOMMENDATION."""
        raw, pool = self.retrieve(state)
        channels = {"m6": [r["track_id"] for r in raw]}
        source_ranks = {}
        for row in raw:
            for source, rank in row.get("evidence", {}).get("source_ranks", {}).items():
                source_ranks.setdefault(source, []).append((rank, row["track_id"]))
        for source, ranks in source_ranks.items():
            channels[source] = [code for _, code in sorted(ranks)]
        if metadata:
            candidates = (cold_start(state, self.finder, self.model, 20) if state["seed_ids"] else pool)
            channels["metadata"] = [r["track_id"] for r in candidates]
        fallback = None
        if semantic:
            from assistant.semantic import semantic_rank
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

    def reply(self, session, text, *, generate=None, trace=None, semantic=False, context_llm=False):
        """Return one turn. Pass generate=ollama to enable LLM reranking."""
        if trace is not None:
            trace.clear()
        start = perf_counter()
        lyrics = lyrics_request(text, self.finder.nlu.artists)
        if lyrics:
            if not lyrics['query']:
                msg = "Bạn nhớ những từ nào trong câu hát?" if lyrics['kind']=='quote' else "Bạn muốn tìm lời về chủ đề nào?"
                return dict(**session.output("clarify", msg), version_label=self.model.version_label,
                            items=[],mode="dialogue",fallback=None,lyrics_request=lyrics)
            parsed = self.finder.parse(lyrics['filters'] or 'nhạc')
            parsed.update(lyrics=lyrics,intent='recommend',titles=[])
            from copy import deepcopy
            draft = deepcopy(session, {id(session.finder): session.finder})
            state = draft.turn(lyrics['filters'] or 'nhạc',parsed=parsed)
            reply = self.lyric_reply(draft,state,lyrics,trace)
            if reply['items']:
                session.__dict__.update(draft.__dict__)
            return reply
        had_context = bool(session.seeds or session.category or session.pending or session.hard or session.soft)
        parsed = None
        if context_llm:
            from assistant.context_nlu import expand
            parsed = self.finder.parse(text)
            info = expand(text, parsed, self.finder)
            if trace is not None:
                trace["context_nlu"] = info
        state = session.turn(text, parsed=parsed)
        if session.lyrics and state["status"]=="ready" and words(text).startswith(
                ("nhac ", "goi y nhac ", "khong tim theo loi", "chuyen sang goi y")):
            session.lyrics = None
        if session.lyrics and state["status"]=="ready":
            return self.lyric_reply(session,state,session.lyrics,trace)
        # A category request can start a session without requiring a seed choice.
        if not had_context and state["status"] in ("confirm", "clarify") and not state["seed_ids"] and not session.category:
            parsed = parsed or self.finder.parse(text)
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
        if self.hybrid:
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
            llm_trace.update(model=ACTIVE_MODEL, prompt=prompt)
            response = generate(prompt, n)
            try:
                import json
                llm_trace["response"] = json.loads(response)
            except (ValueError, TypeError):
                llm_trace["response"] = "invalid_json"
            return response
        def rank_with_seeds(candidates):
            seeds = [self.model.metadata(code) for code in state["seed_ids"]]
            return rerank(candidates, state, logged_generate if trace is not None and generate is not None else generate, seeds=seeds)
        use_llm = generate is not None and (not self.adaptive or
                   route(state, True) == "semantic_preferences")
        if self.hybrid and not use_llm:
            ranked, reason = pool, "hybrid"
        elif not state["seed_ids"]:
            ranked, reason = pool, "cold_start"
        elif not rerankable:
            ranked, reason = pool, "rerank_limit"
        elif self.hybrid:
            # M9 expects original M6 ranks; fusion has its own evidence.
            ranked, reason = rank_with_seeds(pool[:20])
            ranked += pool[20:]
        elif any(r.get("candidate_source") == "catalog" for r in pool):
            ranked, reason = pool, "catalog_fallback"
        elif self.adaptive and route(state, generate is not None) == "simple_query":
            ranked, reason = pool, "simple_query"
        elif self.contextual:
            from assistant.context_rerank import contextual_rerank
            seeds = [self.model.metadata(code) for code in state["seed_ids"]]
            ranked, reason = contextual_rerank(pool, state, seeds,
                logged_generate if trace is not None and generate is not None else generate)
        elif self.score_model is None:
            ranked, reason = rank_with_seeds(pool)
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
        # Keep explicit artist requests intact; otherwise diversify the visible M7 list.
        if not self.hybrid and reason:
            ranked = diversify_artists(ranked, self.finder, state, state.get("quantity", 10))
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
        result["mode"] = ("hybrid" if self.hybrid and reason
                          else "M10" if self.contextual and not reason
                          else "M7" if reason else ("M9" if scores is not None else "M8"))
        result["fallback"] = reason
        quantity = state.get("quantity", 10)
        result["items"] = [self.explain(row, i, state) for i, row in enumerate(ranked[:quantity], 1)]
        if len(ranked) < quantity:
            result["status"] = "shortfall"
            result["message"] = shortfall_message(len(ranked), state, self.finder)
        session.record([r["track_id"] for r in result["items"]])
        if trace is not None:
            trace["final"] = [r["track_id"] for r in result["items"]]
        return result

    def lyric_reply(self,session,state,lyrics,trace):
        from assistant.lyrics import search
        result=dict(**state,version_label=self.model.version_label,items=[],mode="Lyrics",
                    fallback=None,lyrics_request=lyrics)
        if state["status"]!="ready":
            return result
        try:
            with threadpool_limits(limits=1,user_api="blas"):
                rows,msg=search(self,state,lyrics,trace)
        except (OSError,ValueError,TimeoutError):
            result.update(status="clarify",fallback="lyrics_unavailable",
                          message="Chưa thể tra cứu lời. Hãy kiểm tra dữ liệu và Ollama BGE-M3.")
            return result
        if not rows:
            result.update(status="clarify",message=msg)
            if state["hard_constraints"] and lyrics["kind"]=="topic":
                result["message"]+=" "+shortfall_message(0,state,self.finder)
            return result
        result["items"]=rows
        if len(rows)<state["quantity"]:
            result.update(status="shortfall",message=shortfall_message(len(rows),state,self.finder))
        session.record([r["track_id"] for r in rows])
        if trace is not None:
            trace["final"]=[r["track_id"] for r in rows]
        return result

    def explain(self, row, position, state):
        data = self.finder.rows[self.finder.lookup[row["track_id"]]]
        hard = state["hard_constraints"]
        facts = []
        if hard.get("language") or hard.get("exclude_language"):
            facts.append("Ngôn ngữ theo ZingMP3 là " + ("tiếng Việt" if "vi" in data["language"] else "tiếng Anh"))
        if hard.get("genres") or hard.get("exclude_genres"):
            facts.append("Nhãn trên Zing gồm " + ", ".join(row["genre"]))
        if hard.get("artists") or hard.get("exclude_artists"):
            facts.append("Nghệ sĩ được ghi nhận là " + row["artist"])
        if any(k in hard for k in ("year_min", "year_max", "exclude_year_ranges")):
            facts.append(f"Năm công bố trên Zing là {data['year']}")
        return {**row, "retrieval_rank": row["rank"], "final_rank": position,
                "filter_reason": ". ".join(facts) + "." if facts else None}
