"""Collect a new preselected public sample without category pagination URLs."""
import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import experiments.dialogue.nct_holdout as h

PREVIOUS = h.OUT
h.OUT = h.ROOT / "source/nct_holdout_v3"
SEED = "ds300-nct-holdout-3"
PAGES = range(1, 6)
EXTRA_PREVIOUS = ()


def plan():
    h.OUT.mkdir(exist_ok=True)
    dest = h.OUT / "plan.json"
    if dest.exists():
        raise FileExistsError(dest)
    previous = {r["id"] for folder in (PREVIOUS, *EXTRA_PREVIOUS)
                for r in h.read(folder / "plan.json")["urls"]}
    web, selected = h.PublicPages(), {}
    for genre in h.GENRES:
        found = {}
        for page in PAGES:
            suffix = "" if page == 1 else f".{page}"
            soup, url = web.get(f"{h.BASE}/playlist/{genre}{suffix}.html")
            # Only actual playlist links have a 12-character identifier.
            for a in soup.select("a[href]"):
                match = re.fullmatch(re.escape(h.BASE) + r"/playlist/[^/]+\.([A-Za-z0-9]{12})\.html", a["href"])
                if match and match[1] not in previous:
                    found[match[1]] = a["href"]
        order = sorted(found, key=lambda x: hashlib.sha256(f"{SEED}:{genre}:{x}".encode()).digest())
        for code in order[:40]:
            selected.setdefault(code, dict(id=code, genre=genre, url=found[code]))
    rows = [selected[k] for k in sorted(selected)]
    if not rows:
        raise ValueError("No playlist URLs")
    with dest.open("x", encoding="utf8") as f:
        json.dump(dict(seed=SEED, date=str(date.today()), rule=f"40 IDs per genre, public pages {list(PAGES)}, excluding previous plans",
                       urls=rows), f, ensure_ascii=False, indent=2)
    print("Frozen", len(rows), flush=True)


def freeze():
    # h.freeze checks against Zing; also exclude near-duplicates of the earlier NCT sample.
    rows = h.lines(h.OUT / "playlists.jsonl")
    assert len(rows) == len(h.read(h.OUT / "plan.json")["urls"])
    sets = [set(r["track_ids"]) for r in h.lines(h.ROOT / "data/processed/playlists.jsonl")]
    for folder in (PREVIOUS, *EXTRA_PREVIOUS):
        sets += [set(r["mapped"]) for r in h.lines(folder / "playlists.jsonl") if len(r["mapped"]) >= 4]
    queries, audit = [], []
    import random
    for r in rows:
        ids = set(r["mapped"])
        similarity = max((len(ids & s) / len(ids | s) for s in sets), default=0) if ids else 0
        status = "too_few" if len(ids) < 4 else "near_duplicate" if similarity >= .9 else "accepted"
        audit.append(dict(id=r["id"], mapped=len(ids), max_jaccard=similarity, status=status))
        if status == "accepted":
            ordered = sorted(ids)
            random.Random(f"{SEED}:{r['id']}").shuffle(ordered)
            queries.append(dict(id=r["id"], seeds=ordered[:3], targets=ordered[3:], url=r["url"]))
            sets.append(ids)
    for name, data in (("audit.json", audit), ("queries.json", queries)):
        with (h.OUT / name).open("x", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print("Accepted", len(queries), "/", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "collect", "freeze", "evaluate", "score"))
    action = p.parse_args().action
    if action == "plan":
        plan()
    elif action == "collect":
        h.collect()
    elif action == "freeze":
        freeze()
    else:
        from experiments.dialogue import nct_evaluate as e
        e.OUT = h.OUT
        e.DEST = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nct_v3.jsonl"
        e.run(0) if action == "evaluate" else e.score()
