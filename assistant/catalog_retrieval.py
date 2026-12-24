"""Additional catalog retrieval and evidence-based preference scoring for the dialogue layer."""
from heapq import nlargest
from assistant.nlu import words
from assistant.seeds import matches, EXPAND


def preference(row, state):
    soft = state["soft_preferences"]
    evidence = {}
    for key, actual in (("artists", row["artists"]), ("genres", row["genres"]), ("language", row["language"])):
        wanted = soft.get(key, [])
        if wanted:
            if key == "artists":
                wanted = list(map(words, wanted))
            evidence[key] = float(bool(set(wanted) & actual))
    if "year_min" in soft or "year_max" in soft:
        evidence["year"] = float(bool(row["year"]) and soft.get("year_min", 0) <= row["year"] <= soft.get("year_max", 9999))
    moods = set(soft.get("mood", []))
    if "gentle" in moods:
        moods.add("relaxing")
    contexts = {"study": "relaxing", "work": "relaxing", "sleep": "relaxing",
                "rain": "sad", "exercise": "energetic", "party": "energetic",
                "drive": "energetic", "wedding": "romantic", "night": "relaxing"}
    moods.update(contexts[c] for c in soft.get("context", []) if c in contexts)
    moods.update(EXPAND[x] for x in list(moods) if x in EXPAND)
    avoid = set(soft.get("exclude_mood", []))
    avoid.update(EXPAND[x] for x in list(avoid) if x in EXPAND)
    moods.difference_update(avoid)
    predicted = set(row.get("predicted_moods", ()))
    if moods and predicted:
        evidence["mood_predicted"] = float(bool(predicted & moods))
    elif moods and row["mood"]:
        evidence["mood_weak"] = float(row["mood"] in moods)
    if soft.get("exclude_mood") and predicted:
        evidence["avoid_mood_predicted"] = float(not bool(predicted & avoid))
    elif soft.get("exclude_mood") and row["mood"]:
        evidence["avoid_mood_weak"] = float(row["mood"] not in avoid)
    if state.get("similar_artists"):
        evidence["artist_similarity"] = float(bool(row["artists"] & set(map(words, state["similar_artists"]))))
    return (sum(evidence.values()) / len(evidence) if evidence else 0.0), evidence


def diversify_artists(rows, finder, state, limit=10):
    """Limit repeats when an alternative is within three original positions."""
    if (state.get("hard_constraints", {}).get("artists") or
            state.get("soft_preferences", {}).get("artists") or state.get("similar_artists")):
        return rows
    def primary(row):
        return words(finder.rows[finder.lookup[row["track_id"]]]["artist"].split(", ")[0])

    counts, chosen, remaining = {}, [], list(rows)
    while remaining and len(chosen) < limit:
        index = next((i for i, row in enumerate(remaining[:4]) if counts.get(primary(row), 0) < 3), 0)
        row = remaining.pop(index)
        artist = primary(row)
        chosen.append(row)
        if artist:
            counts[artist] = counts.get(artist, 0) + 1
    return chosen + remaining


def extend(raw, state, finder, model, limit=100):
    """Search the full catalog when M6 cannot supply enough verified candidates."""
    excluded = set(state["excluded_ids"]) | set(state["seed_ids"])
    seen = set(excluded)
    rows = []
    for r in raw:
        code = r["track_id"]
        if code in seen:
            continue
        seen.add(code)
        data = finder.rows[finder.lookup[code]]
        if matches(data, state["hard_constraints"]):
            score, evidence = preference(data, state)
            rows.append({**r, "candidate_source": "m6", "preference_score": score, "preference_evidence": evidence})
    if len(rows) < limit:
        def eligible():
            for data in finder.rows:
                code = data["track_id"]
                if code in seen or not matches(data, state["hard_constraints"]):
                    continue
                score, evidence = preference(data, state)
                yield (score, data["support"], code, evidence)
        for score, support, code, evidence in nlargest(limit-len(rows), eligible(), key=lambda x: (x[0], x[1], x[2])):
            rows.append({**model.metadata(code), "rank": None, "score": None,
                         "reason": "Tìm từ danh mục theo điều kiện và mức xuất hiện trong playlist Train.",
                         "evidence": {}, "candidate_source": "catalog", "preference_score": score,
                         "preference_evidence": evidence})
    # Preserve M6 ordering when there is no usable preference evidence.
    if state["soft_preferences"] or state.get("similar_artists"):
        rows.sort(key=lambda r: -(0.65 * r["preference_score"] +
                    0.35 * (1 / (1 + (r["rank"] or 101)))))
    return rows[:limit]


def cold_start(state, finder, model, limit=20):
    """Rank verifiable catalog items using train support and supplied preferences."""
    excluded = set(state["excluded_ids"]) | set(state["seed_ids"])
    def eligible():
        for data in finder.rows:
            if data["track_id"] in excluded or not matches(data, state["hard_constraints"]):
                continue
            score, evidence = preference(data, state)
            yield (score, data["support"], data["track_id"], evidence)
    return [{**model.metadata(code), "rank": None, "score": None,
             "reason": "Chọn theo điều kiện và mức xuất hiện trong playlist Train.",
             "evidence": {}, "candidate_source": "catalog", "preference_score": score,
             "preference_evidence": evidence}
            for score, _, code, evidence in nlargest(limit, eligible(), key=lambda x: (x[0], x[1], x[2]))]


def fuse_channels(channels, state, finder, model, limit=20):
    """Fuse actual channel ranks and normalized preference evidence."""
    excluded = set(state["excluded_ids"]) | set(state["seed_ids"])
    evidence = {}
    for name, ids in channels.items():
        seen = set()
        for rank, code in enumerate(ids, 1):
            code = finder.canonical(code)
            if code in seen or code in excluded:
                continue
            seen.add(code)
            data = finder.rows[finder.lookup[code]]
            if matches(data, state["hard_constraints"]):
                evidence.setdefault(code, {})[name] = rank
    rows = []
    max_rrf = sum(1 / 61 for ids in channels.values() if ids) or 1
    for code, ranks in evidence.items():
        data = finder.rows[finder.lookup[code]]
        pref, facts = preference(data, state)
        rrf = sum(1 / (60 + r) for r in ranks.values())
        normalized = rrf / max_rrf
        # Fixed, interpretable baseline weights; no claim of optimality.
        combined = .7 * normalized + .3 * pref if facts else normalized
        rows.append({**model.metadata(code), "rank": None, "score": combined,
                     "candidate_source": "fusion", "reason": "Kết hợp thứ hạng từ các kênh tìm kiếm.",
                     "evidence": {"channel_ranks": ranks, "rrf": rrf,
                                  "rrf_normalized": normalized, "combined": combined}, "preference_score": pref,
                     "preference_evidence": facts})
    return sorted(rows, key=lambda r: (-r["score"], r["track_id"]))[:limit]
