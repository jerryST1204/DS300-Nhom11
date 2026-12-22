"""Local BGE-M3 retrieval over catalog metadata, with a bounded vector cache."""
import json
from functools import lru_cache
from collections import OrderedDict
from threading import Lock
from urllib.request import Request, urlopen
import numpy as np
from music_conversation.nlu import words


def embed(texts):
    req = Request("http://127.0.0.1:11434/api/embed",
                  json.dumps(dict(model="bge-m3:latest", input=texts, options={"num_gpu": 0})).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=45) as response:
        x = np.asarray(json.load(response)["embeddings"], dtype=np.float32)
    if x.ndim != 2 or len(x) != len(texts) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding response")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@lru_cache(maxsize=64)
def vectors(documents):
    return embed(list(documents))


_documents = OrderedDict()
_lock = Lock()


def document_vectors(documents):
    # Cache individual documents so overlapping candidate pools reuse embeddings.
    with _lock:
        missing = list(dict.fromkeys(d for d in documents if d not in _documents))
        for i in range(0, len(missing), 32):
            batch = missing[i:i+32]
            _documents.update(zip(batch, embed(batch)))
        result = np.stack([_documents[d] for d in documents])
        for d in documents:
            _documents.move_to_end(d)
        while len(_documents) > 8192:
            _documents.popitem(last=False)
    return result


def semantic_rank(finder, ids, query):
    """Compare query and catalog metadata in the same BGE-M3 space."""
    if not ids:
        return []
    def document(code):
        r = finder.rows[finder.lookup[code]]
        return " | ".join([r["title"], r["artist"], ", ".join(sorted(r["genres"])), r["mood"] or ""])
    q = embed([query])[0]
    docs = tuple(document(code) for code in ids)
    scores = document_vectors(docs) @ q
    return [ids[i] for i in np.argsort(-scores, kind="stable")]


def semantic_search(finder, query, limit=20, allowed=None):
    # Lexical metadata shortlist keeps local CPU inference bounded.
    terms = set(words(query).split())
    def doc(row):
        return " | ".join([row["title"], row["artist"], ", ".join(sorted(row["genres"])),
                           row["mood"] or ""])
    candidates = (r for r in finder.rows if allowed is None or r["track_id"] in allowed)
    rows = sorted(candidates, key=lambda r: (len(terms & set(words(doc(r)).split())), r["support"]),
                  reverse=True)[:128]
    if not rows:
        return []
    q = embed([query])[0]
    docs = tuple(doc(r) for r in rows)
    scores = document_vectors(docs) @ q
    return [rows[i]["track_id"] for i in np.argsort(-scores, kind="stable")[:limit]]

