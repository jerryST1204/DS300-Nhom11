"""Audit pairwise playlist Jaccard overlap on the full 28,665-track split."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from scipy.sparse import load_npz

from load_data import read


def main():
    root = Path("data/splits/full")
    mapping = read(root / "playlist_ids.json")
    sets = {}
    for split in ("train", "val", "test"):
        x = load_npz(root / f"{split}.npz").tocsr()
        pids = mapping[split]
        assert x.shape[0] == len(pids), f"Row mismatch for {split}"
        sets[split] = {
            p: frozenset(x.indices[x.indptr[i]:x.indptr[i + 1]])
            for i, p in enumerate(pids)
        }

    out_dir = Path("reports/full_28k")
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_summary = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        postings = defaultdict(list)
        for p, s in sets[a].items():
            for t in s:
                postings[t].append(p)
        hits_07 = []
        max_j = {}
        for p, s in sets[b].items():
            counts = Counter(q for t in s for q in postings[t])
            best = 0.0
            for q, n in counts.items():
                other = sets[a][q]
                j = n / (len(s) + len(other) - n)
                if j > best:
                    best = j
                if j >= 0.7:
                    hits_07.append(dict(left=q, right=p, jaccard=float(j)))
            max_j[p] = best
        hits_07.sort(key=lambda r: -r["jaccard"])
        hits_08 = [r for r in hits_07 if r["jaccard"] >= 0.8]
        hits_09 = [r for r in hits_07 if r["jaccard"] >= 0.9]
        pairs_summary[f"{a}_{b}"] = {
            "counts": {
                "ge_0_7": len(hits_07),
                "ge_0_8": len(hits_08),
                "ge_0_9": len(hits_09),
            },
            "max_jaccard": max(max_j.values(), default=0.0),
            "hits_ge_0_7": hits_07,
            "hits_ge_0_8": hits_08,
            "hits_ge_0_9": hits_09,
        }

    report = {
        "catalog_split": "data/splits/full",
        "playlists": {k: len(v) for k, v in sets.items()},
        "id_overlap": {
            "train_val": len(set(sets["train"]) & set(sets["val"])),
            "train_test": len(set(sets["train"]) & set(sets["test"])),
            "val_test": len(set(sets["val"]) & set(sets["test"])),
        },
        "pairs": pairs_summary,
    }
    out_path = out_dir / "jaccard_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({
        "playlists": report["playlists"],
        "id_overlap": report["id_overlap"],
        "counts": {k: v["counts"] for k, v in pairs_summary.items()},
        "max_jaccard": {k: round(v["max_jaccard"], 4) for k, v in pairs_summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
