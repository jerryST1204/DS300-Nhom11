"""Local BGE-M3 retrieval over catalog metadata, with a bounded vector cache."""
import json
from functools import lru_cache
from urllib.request import Request, urlopen
import numpy as np
from tv3.nlu import words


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
    scores = np.concatenate([vectors(docs[i:i+32]) @ q for i in range(0, len(docs), 32)])
    return [rows[i]["track_id"] for i in np.argsort(-scores, kind="stable")[:limit]]

