"""Compare frozen Mood variants with the independently filled listening CSV."""
import csv
import json
from pathlib import Path

from sklearn.metrics import f1_score, precision_recall_fscore_support

BASE = Path("reports/audio_mood_experiments")
KEYS = ["sad", "happy", "chill", "energetic", "nostalgic", "romantic", "tense", "solemn"]
NAMES = ["Buồn", "Vui", "Thư giãn", "Năng động", "Hoài niệm", "Lãng mạn", "Căng thẳng", "Trang nghiêm"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = read(BASE / "audit/listen100_template.csv")
    tracks = {r["track_id"]: r for r in read(BASE / "calibration/tracks.csv")}
    seen, valid, excluded = set(), [], []
    for r in rows:
        if not r["labels"].strip() or r["uncertain"].strip() == "1":
            continue
        tid = r["track_id"]
        if tid in seen or tid not in tracks:
            raise ValueError(f"Duplicate or unknown ID {tid}")
        seen.add(tid)
        labels = {s.strip().lower() for s in r["labels"].replace("|", ",").split(",") if s.strip()}
        if labels - set(KEYS):
            excluded.append(dict(id=tid, unsupported=sorted(labels - set(KEYS))))
            continue
        valid.append((tid, labels))
    truth = [[k in labels for k in KEYS] for _, labels in valid]
    result = dict(filled=len(seen), valid=len(valid), excluded=excluded, support={
        k: sum(k in labels for _, labels in valid) for k in KEYS}, scores={})
    for method in ("previous", "calibration_only", "descriptions_only", "combined"):
        result["scores"][method] = {}
        for n in (2, 3):
            pred = [[name in tracks[t][method].split(" / ")[:n] for name in NAMES] for t, _ in valid]
            _, _, per_label, _ = precision_recall_fscore_support(truth, pred, average=None, zero_division=0)
            supported = [v for k, v in zip(KEYS, per_label) if result["support"][k]]
            result["scores"][method][f"top{n}"] = dict(
                micro=float(f1_score(truth, pred, average="micro", zero_division=0)),
                macro_supported=float(sum(supported) / len(supported)),
                macro8=float(sum(per_label) / 8))
    path = BASE / "audit/listener_evaluation.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "excluded"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
