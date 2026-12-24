"""Local-only HTTP interface for the DS300 model laboratory."""
import argparse
import ctypes
import json
import os
import secrets
import shutil
import subprocess
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit
from urllib.request import urlopen

from assistant.engine import MusicEngine
from assistant.nlu import words
from assistant.profile import Profile
from assistant.semantic import semantic_search

ROOT = Path(__file__).resolve().parent
LOCK = RLock()
SESSIONS = {}
START = time.perf_counter()
ENGINE = None
HYBRID = None
INIT_MS = None


def engine():
    global ENGINE, INIT_MS
    if ENGINE is None:
        ENGINE = MusicEngine(adaptive=True)
        INIT_MS = round((time.perf_counter()-START)*1000)
    return ENGINE


def hybrid_engine():
    global HYBRID
    if HYBRID is None:
        from copy import copy
        HYBRID = copy(engine())
        HYBRID.hybrid = True
    return HYBRID


def session(token):
    with LOCK:
        if token not in SESSIONS:
            if len(SESSIONS) >= 100:
                SESSIONS.pop(next(iter(SESSIONS)))
            e = engine()
            SESSIONS[token] = (e.session(), Profile(e), [], RLock())
        return SESSIONS[token]


def catalog_row(code):
    e = engine()
    return e.model.metadata(e.finder.canonical(code))


def health():
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                           "--format=csv,noheader"], timeout=3, text=True).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import psutil
        cpu_usage = psutil.cpu_percent(interval=None)
        process_memory = psutil.Process().memory_info().rss
    except ImportError:
        cpu_usage = process_memory = None
    manifest = json.loads((ROOT.parent / "data" / "manifest.json").read_text(encoding="utf8"))
    return dict(dataset="VieMuse Audio + Lyrics 12k" if engine().model.multimodal_config else f"V{manifest['version']}", catalog_size=len(engine().finder.rows), model_loaded=True,
                init_ms=INIT_MS, gpu=gpu,
                cpu=os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
                cpu_percent=cpu_usage, process_memory_bytes=process_memory,
                memory_bytes=memory_bytes(), sessions=len(SESSIONS),
                cache="RAM", default="NLU quy tắc → M6 → M7")


def memory_bytes():
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ("total", "avail", "page_total", "page_avail",
                                                    "virtual_total", "virtual_avail", "extended")]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return dict(total=m.total, available=m.avail)
    return None


def search(query, filters, semantic=False):
    from assistant.seeds import matches
    from difflib import SequenceMatcher
    e = engine()
    q = words(query)
    if len(q) > 200:
        raise ValueError("Từ khóa quá dài.")
    rows = [r for r in e.finder.rows if matches(r, filters)]
    def score(r):
        text = words(r["title"] + " " + r["artist"])
        if not q:
            return r["support"]
        if q in text:
            return 2 + len(q)/max(len(text), 1)
        return SequenceMatcher(None, q, text).ratio()
    if semantic:
        if not query.strip():
            raise ValueError("Nhập truy vấn cho tìm kiếm ngữ nghĩa.")
        allowed = {r["track_id"] for r in rows}
        ids = semantic_search(e.finder, query, 100, allowed=allowed)
        rows = [e.finder.rows[e.finder.lookup[x]] for x in ids if x in allowed]
    else:
        rows.sort(key=score, reverse=True)
        rows = [r for r in rows[:100] if not q or score(r) >= .25]
    return [catalog_row(r["track_id"]) for r in rows[:30]]


@lru_cache(maxsize=1)
def models():
    from load_data import load_catalog, load_split
    from recommendation.final_eval import build_models
    from recommendation.recommender import zing_settings
    from recommendation.precompute import load_collaborative
    from threadpoolctl import threadpool_limits
    tracks, vectors, masks = load_catalog()
    ids = [t["track_id"] for t in tracks]
    settings = zing_settings()
    with threadpool_limits(limits=1, user_api="blas"):
        pair = load_collaborative(ids, settings)
        model, _ = build_models(settings, load_split()[0]["train"], ids, vectors, masks, collaborative=pair)
    return model


def compare(seeds, names, k):
    from recommendation.evaluator import top_100
    if not 1 <= k <= 100 or not seeds or len(seeds) > 3:
        raise ValueError("Chọn 1–3 bài và Top K từ 1 đến 100.")
    e = engine()
    seeds = list(dict.fromkeys(e.finder.canonical(x) for x in seeds))
    available = models()
    output = {}
    for name in names:
        start = time.perf_counter()
        fallback = None
        if name in available:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1, user_api="blas"):
                raw = available[name](seeds)
                rows = top_100(raw, seeds, e.model.catalog)
            rows = [{**r, **catalog_row(r["track_id"])} for r in rows[:k]]
        elif name in ("m7", "m8", "m9", "m10"):
            from assistant.catalog_retrieval import diversify_artists
            from assistant.scoring import MODELS
            state = dict(status="ready", seed_ids=seeds, excluded_ids=seeds, quantity=k,
                         hard_constraints={}, soft_preferences={}, similar_artists=[])
            _, rows = e.retrieve(state)
            if name != "m7" and len(rows) <= 20 and all(r["rank"] is not None for r in rows):
                from assistant.rerank import rerank
                from assistant.scoring import score_pool, blend
                if name == "m10":
                    from assistant.context_rerank import contextual_rerank
                    rows, fallback = contextual_rerank(rows, state, [catalog_row(s) for s in seeds])
                elif name == "m8":
                    rows, fallback = rerank(rows, state, seeds=[catalog_row(s) for s in seeds])
                else:
                    scores, fallback = score_pool(rows, state, [catalog_row(s) for s in seeds], MODELS[1])
                    rows = [rows[i] for i in blend([r["rank"] or 101 for r in rows], scores, .75)]
            elif name != "m7":
                fallback = "rerank_limit_or_catalog"
            if name == "m7" or fallback:
                rows = diversify_artists(rows, e.finder, state, k)
            rows = rows[:k]
        elif name == "hybrid":
            state = dict(status="ready", seed_ids=seeds, excluded_ids=seeds, quantity=k,
                         hard_constraints={}, soft_preferences={}, similar_artists=[])
            rows, _, fallback = e.hybrid_retrieve(state, "", semantic=False)
            rows = rows[:k]
        else:
            raise ValueError("Model không hợp lệ.")
        output[name] = dict(ms=round((time.perf_counter()-start)*1000, 1), rows=rows, fallback=fallback)
    return output


def evaluation():
    folder = ROOT / "results"
    data = {}
    for rel in ("rerank_study_confirm/summary.json", "relevance_v1_scores.json", "live_v1.json"):
        p = folder / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf8"))
            data[rel] = {k: raw[k] for k in ("summary", "differences", "overall") if k in raw}
    for rel in ("benchmark/dev_post_v2.json", "benchmark/validation_post_v2.json",
                "benchmark/holdout_post_v2.json", "evaluation/hybrid_holdout_v1_summary.json",
                "evaluation/llm_new_dev_v1_summary.json", "evaluation/llm_new_validation_v1_summary.json",
                "evaluation/llm_new_holdout_v1_summary.json", "evaluation/context_holdout_v1_summary.json",
                "evaluation/memory_v3.json", "evaluation/operational_v3.json"):
        p = folder / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf8"))
            data[rel] = ({k: raw[k] for k in ("split", "total", "passed", "families")}
                         if "split" in raw else ({k:v for k,v in raw.items() if k != "cases"}
                                                 if "cases" in raw else raw))
    import csv
    with (folder / "bug_registry.csv").open(encoding="utf8", newline="") as f:
        bugs = list(csv.DictReader(f))
    data["Bug registry"] = dict(total=len(bugs), by_severity={
        s:sum(b["severity"] == s for b in bugs) for s in ("P0", "P1", "P2", "P3")})
    for rel in ("regression/qa_final2.json",):
        p = folder / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf8"))
            data[rel] = dict(adversarial=len(raw["adversarial"]),
                adversarial_pass=sum(not x["errors"] for x in raw["adversarial"]),
                sessions=len(raw["sessions"]), session_pass=sum(not x["errors"] for x in raw["sessions"]))
    return data


def dispatch(body):
    token = body.get("session", "")
    if not isinstance(token, str) or len(token) != 32 or not token.isalnum():
        raise ValueError("Phiên không hợp lệ.")
    c, profile, history, _ = session(token)
    action = body.get("action")
    if action == "health":
        return health()
    if action == "search":
        return search(str(body.get("query", "")), body.get("filters", {}), False)
    if action == "chat":
        query = body.get("query", "")
        trace = {}
        start = time.perf_counter()
        # The final chat pipeline uses rules, M6 retrieval and M7 filtering.
        e = engine()
        reply = e.reply(c, query, generate=None, trace=trace, context_llm=False)
        trace.update(raw_query=query, normalized_query=words(query), status=reply["status"],
                     hard_constraints=reply["hard_constraints"], soft_preferences=reply["soft_preferences"],
                     seed_ids=reply["seed_ids"], fallback=reply["fallback"], mode=reply["mode"],
                     total_ms=round((time.perf_counter()-start)*1000, 1))
        history.append(dict(query=query, status=reply["status"], mode=reply["mode"]))
        del history[:-100]
        return dict(reply=reply, trace=trace, history=history)
    if action == "event":
        profile.event(body["id"], body["kind"])
        code = engine().finder.canonical(body["id"])
        if body["kind"] == "like":
            c.liked.add(code)
            c.blocked.discard(code)
        elif body["kind"] == "dislike":
            c.blocked.add(code)
            c.liked.discard(code)
            c.seeds = [s for s in c.seeds if s != code]
        elif body["kind"] == "skip":
            c.blocked.add(code)
        return dict(liked=sorted(profile.liked), disliked=sorted(profile.disliked), skipped=sorted(profile.skipped))
    if action == "playlist":
        if body.get("query"):
            count = body.get("count", 10)
            if type(count) is not int or not 1 <= count <= 100:
                raise ValueError("Số bài phải từ 1 đến 100.")
            request = engine().session()
            reply = engine().reply(request, f"Gợi ý {count} bài " + body["query"], generate=None)
            if reply["status"] != "ready":
                raise ValueError(reply["message"] or "Hãy mô tả rõ thể loại hoặc ngôn ngữ.")
            rows = [r for r in reply["items"] if r["track_id"] not in profile.disliked | profile.skipped]
            profile.playlist = [r["track_id"] for r in rows]
            return rows
        return profile.generate(body.get("seeds", []), body.get("count", 10))
    if action == "edit":
        return profile.edit(body["id"], bool(body.get("add")))
    if action == "next":
        return profile.next(body["id"])
    if action == "profile":
        return dict(liked=sorted(profile.liked), disliked=sorted(profile.disliked), skipped=sorted(profile.skipped),
                    events=profile.events, playlist=profile.playlist)
    if action == "reset":
        c.reset()
        profile.reset()
        history.clear()
        return dict(ok=True)
    if action == "compare":
        names = body.get("models", ["m6", "m7"])
        if any(n not in {f"m{i}" for i in range(8)} for n in names):
            raise ValueError("Bản chính chỉ hỗ trợ M0–M7.")
        return compare(body.get("seeds", []), names, int(body.get("k", 10)))
    if action == "evaluation":
        return evaluation()
    raise ValueError("Thao tác không hợp lệ.")


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/":
            self.send(404, b"Not found", "text/plain")
            return
        self.send(200, (ROOT / "lab.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        try:
            if self.path != "/api" or self.headers.get_content_type() != "application/json":
                raise ValueError("Yêu cầu không hợp lệ.")
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                raise ValueError("Origin không hợp lệ.")
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                raise ValueError("Dữ liệu quá lớn.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("JSON không hợp lệ.")
            token = body.get("session", "")
            if not isinstance(token, str) or len(token) != 32 or not token.isalnum():
                raise ValueError("Phiên không hợp lệ.")
            # Serialize turns within a session while allowing other sessions to proceed.
            with session(token)[3]:
                result = dispatch(body)
            self.send(200, json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            self.send(400, json.dumps(dict(error=str(exc)), ensure_ascii=False).encode(), "application/json; charset=utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    server = LocalServer(("127.0.0.1", args.port), Handler)
    print(f"DS300 Music Recommendation Lab http://127.0.0.1:{args.port}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()


