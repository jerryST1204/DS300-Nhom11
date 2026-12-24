"""Select an artist-repeat cap on development playlists, then test once."""
import json
import random
from pathlib import Path

from load_data import load_split
from recommendation.evaluator import ndcg_at_k
from assistant.catalog_retrieval import diversify_artists
from experiments.dialogue.context_study import MusicEngine, splits
from experiments.dialogue.llm_study import split_queries
from assistant.nlu import words
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"
MANIFEST = ROOT / "diversity_study_manifest.json"
RESULT = ROOT / "diversity_study.json"
OPTIONS = [(2, 2), (3, 2), (3, 4), (4, 4)]


def diversify(ids, artists, cap, window):
    if cap == 0:
        return list(ids)
    counts, chosen, rest = {}, [], list(ids)
    while rest and len(chosen) < 10:
        i = next((i for i, x in enumerate(rest[:window]) if counts.get(artists[x], 0) < cap), 0)
        x = rest.pop(i)
        chosen.append(x)
        if artists[x]:
            counts[artists[x]] = counts.get(artists[x], 0) + 1
    return chosen + rest


def prepare():
    queries = {q["playlist_id"]: q for q in load_split()[2] if q["split"] == "val"}
    used = {q["playlist_id"] for groups in (splits(), split_queries()) for g in groups.values() for q in g}
    def scan(value):
        if isinstance(value, dict):
            for v in value.values():
                scan(v)
        elif isinstance(value, list):
            for v in value:
                scan(v)
        elif isinstance(value, str) and value in queries:
            used.add(value)
    for p in ROOT.parent.rglob("*"):
        if p.suffix not in (".json", ".jsonl") or p == MANIFEST:
            continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf8").splitlines():
                scan(json.loads(line))
        else:
            scan(json.loads(p.read_text(encoding="utf8")))
    remaining = sorted(set(queries) - used)
    random.Random(3021).shuffle(remaining)
    if len(remaining) < 80:
        raise ValueError("Insufficient unused the dialogue layer validation playlists")
    with MANIFEST.open("x", encoding="utf8") as f:
        json.dump(dict(seed=3021, dev=remaining[:20], validation=remaining[20:40],
                       holdout=remaining[40:80], options=OPTIONS,
                       max_ndcg_loss=.005), f, indent=2)
    print(MANIFEST)


def run():
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    queries = {q["playlist_id"]: q for q in load_split()[2] if q["split"] == "val"}
    engine, rows = MusicEngine(), {}
    selected = None
    for split in ("dev", "validation", "holdout"):
        batch = []
        for pid in manifest[split]:
            q = queries[pid]
            state = dict(status="ready", seed_ids=q["seed_ids"], excluded_ids=q["excluded_ids"],
                         hard_constraints={}, soft_preferences={}, similar_artists=[], quantity=10)
            _, pool = engine.retrieve(state)
            pool = pool[:20]
            ids = [r["track_id"] for r in pool]
            artists = {x: words(engine.finder.rows[engine.finder.lookup[x]]["artist"].split(", ")[0]) for x in ids}
            current = [r["track_id"] for r in diversify_artists(pool, engine.finder, state)]
            assert diversify(ids, artists, 3, 4) == current
            ranks = {"M6": ids, "M7": current, "0/1": ids}
            options = manifest["options"] if split == "dev" else [selected]
            for cap, window in options:
                ranks[f"{cap}/{window}"] = diversify(ids, artists, cap, window)
            targets = q["target_ids"]
            metrics = {name: dict(ndcg10=ndcg_at_k(order, targets, 10),
                                  artists=len({artists[x] for x in order[:10]}))
                       for name, order in ranks.items()}
            batch.append(dict(id=pid, metrics=metrics))
        def mean(name, metric):
            return sum(r["metrics"][name][metric] for r in batch) / len(batch)
        if split == "dev":
            feasible = [o for o in manifest["options"] if mean(f"{o[0]}/{o[1]}", "ndcg10")
                        >= mean("M6", "ndcg10") - manifest["max_ndcg_loss"]]
            selected = max(feasible, key=lambda o: (mean(f"{o[0]}/{o[1]}", "artists"),
                           mean(f"{o[0]}/{o[1]}", "ndcg10"))) if feasible else [0, 1]
        rows[split] = batch
    summary = {}
    name = f"{selected[0]}/{selected[1]}"
    for split, batch in rows.items():
        methods = batch[0]["metrics"]
        summary[split] = {m: {k: sum(r["metrics"][m][k] for r in batch)/len(batch)
                              for k in methods[m]} for m in methods}
        summary[split]["selected_minus_M6_ndcg"] = paired(
            [r["metrics"][name][ "ndcg10"] for r in batch],
            [r["metrics"]["M6"]["ndcg10"] for r in batch])
        summary[split]["M7_minus_M6"] = {
            metric: paired([r["metrics"]["M7"][metric] for r in batch],
                           [r["metrics"]["M6"][metric] for r in batch])
            for metric in ("ndcg10", "artists")}
    with RESULT.open("x", encoding="utf8") as f:
        json.dump(dict(selected=selected, summary=summary, rows=rows), f, indent=2)
    print(json.dumps(dict(selected=selected, summary=summary), indent=2))


if __name__ == "__main__":
    import sys
    {"prepare": prepare, "run": run}[sys.argv[1]]()
