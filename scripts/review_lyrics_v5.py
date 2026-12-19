"""Rà nhãn và tạo vector lời bài hát cục bộ, không lưu lời đầy đủ."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import requests
from bs4 import BeautifulSoup
from scipy.sparse import load_npz

from collect_v5 import ROOT, WORK, get, write_lines

VI = re.compile("[ăâđêôơưàáảãạấầẩẫậắằẳẵặèéẻẽẹếềểễệìíỉĩịòóỏõọốồổỗộớờởỡợùúủũụứừửữựỳýỷỹỵ]", re.I)
EN = set("the and you your i my we me to of in is are was with for that this love when if will would but it not be on".split())


def evidence(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    vi = sum(bool(VI.search(w)) for w in words)
    en = sum(w in EN for w in words)
    n = len(words)
    if n >= 40 and vi >= 8 and vi / n >= .06:
        label = "vi"
    elif n >= 40 and vi <= 1 and en >= 8 and en / n >= .12:
        label = "en"
    else:
        label = ""
    return dict(words=n, vi_hits=vi, en_hits=en, proposed=label)


def main():
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    support = load_npz(ROOT / "data/splits/full/train.npz").getnnz(axis=0)
    pool = [t for t in tracks if t["page_url"] and support[int(t["song_id"])] > 0
            and "provisional" in t["language_basis"]]
    pool.sort(key=lambda t: (support[int(t["song_id"])],
                             hashlib.sha256(("ds300-lyrics-42:" + t["track_id"]).encode()).hexdigest()))
    chosen = pool[:600]
    plan = WORK / "lyrics_plan.json"
    if not plan.exists():
        plan.write_text(json.dumps([t["track_id"] for t in chosen]), encoding="utf8")
    else:
        ids = json.loads(plan.read_text(encoding="utf8"))
        lookup = {t["track_id"]: t for t in tracks}
        chosen = [lookup[i] for i in ids]
    evidence_path = WORK / "lyrics_evidence.jsonl"
    done = {}
    if evidence_path.exists():
        done = {r["track_id"]: r for r in map(json.loads, evidence_path.read_text(encoding="utf8").splitlines())}
    vectors = WORK / "lyric_vectors"
    vectors.mkdir(exist_ok=True)
    batch = []

    def flush():
        if not batch:
            return
        response = requests.post("http://localhost:11434/api/embed", timeout=300,
            json={"model": "bge-m3", "input": [text for _, text in batch], "options": {"num_gpu": 0}})
        response.raise_for_status()
        a = np.asarray(response.json()["embeddings"], dtype=np.float32)
        if a.shape != (len(batch), 1024) or not np.isfinite(a).all():
            raise ValueError("Unexpected embedding shape")
        for (row, _), vector in zip(batch, a):
            np.save(vectors / (row["track_id"] + ".npy"), vector)
            row["has_vector"] = True
        save = [row for row, _ in batch]
        with evidence_path.open("a", encoding="utf8") as f:
            for row in save:
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                done[row["track_id"]] = row
        batch.clear()

    for n, t in enumerate(chosen, 1):
        if t["track_id"] in done:
            continue
        row = dict(track_id=t["track_id"], old_language=t["language"], url=t["page_url"],
                   words=0, vi_hits=0, en_hits=0, proposed="", has_vector=False)
        try:
            r = get(t["page_url"].replace("zingmp3.vn", "m.zingmp3.vn"))
            node = BeautifulSoup(r.content, "html.parser").select_one(".lyrics-wrapper .lyrics-text")
            text = node.get_text(" ", strip=True) if node else ""
            row.update(evidence(text))
        except requests.RequestException:
            text = ""
        if row["words"] >= 40:
            batch.append((row, text[:6000]))
            if len(batch) >= 16:
                flush()
        else:
            with evidence_path.open("a", encoding="utf8") as f:
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
        if n % 50 == 0:
            print("Lyrics", n, "/", len(chosen), flush=True)
    flush()


if __name__ == "__main__":
    main()
