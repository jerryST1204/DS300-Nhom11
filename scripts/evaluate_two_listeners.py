"""Compare two sets of listener labels with frozen Mood predictions."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from scripts.evaluate_listen100 import BASE, KEYS, NAMES, read


def main(path):
    rows = read(path)
    tracks = {r["track_id"]: r for r in read(BASE / "calibration/tracks.csv")}
    ids = [r["track_id"] for r in rows]
    assert len(ids) == len(set(ids)) and set(ids) <= tracks.keys()
    def labels(s):
        values = {v.strip().lower() for v in s.split(",") if v.strip()}
        if values - set(KEYS):
            raise ValueError(values - set(KEYS))
        return [k in values for k in KEYS]
    groups = {}
    for person in "AB":
        groups[person] = [(r, labels(r["labels_"+person])) for r in rows
                          if r["uncertain_"+person] == "0" and r["labels_"+person].strip()]
    a, b = ({r["track_id"]: v for r, v in groups[p]} for p in "AB")
    common = sorted(a.keys() & b.keys())
    agreement = {}
    if common:
        x, y = np.array([a[t] for t in common]), np.array([b[t] for t in common])
        agreement = dict(n=len(common), exact=float(np.all(x == y, axis=1).mean()),
                         jaccard=float(np.mean((x & y).sum(1) / np.maximum((x | y).sum(1), 1))),
                         kappa={k: float(cohen_kappa_score(x[:, i], y[:, i]))
                                if len(set(x[:, i]) | set(y[:, i])) > 1 else None
                                for i, k in enumerate(KEYS)})
    result = dict(rows=len(rows), valid={p: len(g) for p, g in groups.items()},
                  support={p: dict(zip(KEYS, np.array([v for _, v in g]).sum(0).tolist()))
                           for p, g in groups.items()}, agreement=agreement, scores={})
    for p, group in groups.items():
        truth = [v for _, v in group]
        result["scores"][p] = {}
        for method in ("previous", "calibration_only", "descriptions_only", "combined"):
            result["scores"][p][method] = {}
            for n in (2, 3):
                pred = [[name in tracks[r["track_id"]][method].split(" / ")[:n] for name in NAMES]
                        for r, _ in group]
                supported = np.flatnonzero(np.array(truth).sum(0))
                result["scores"][p][method][f"top{n}"] = dict(
                    micro=float(f1_score(truth, pred, average="micro", zero_division=0)),
                    macro8=float(f1_score(truth, pred, average="macro", zero_division=0)),
                    macro_supported=float(f1_score(truth, pred, average="macro", labels=supported, zero_division=0)))
    out = BASE / "audit/two_listener_evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
