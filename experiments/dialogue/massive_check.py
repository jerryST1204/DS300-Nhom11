"""Evaluate supported genre extraction on the untouched Vietnamese MASSIVE test split."""
import json
import re
import unicodedata
import argparse
from pathlib import Path

from assistant.nlu import MusicNLU, words

ROOT = (Path(__file__).resolve().parents[2] / "assistant")
GENRES = {"rock": "rock", "rap": "rap", "jazz": "jazz", "pop": "pop", "indie rock": "indie_rock",
          "hip hop": "rap", "tru tinh": "tru_tinh", "nhac pop": "pop", "nhac jazz": "jazz",
          "nhac jazz muot ma": "jazz", "pop mix": "pop", "rock north roll": "rock"}


def run(partition="test"):
    filename = "vi_test.json" if partition == "test" else f"vi_{partition}_play_music.json"
    source = json.loads((ROOT / "fixtures/massive" / filename).read_text(encoding="utf8"))
    model, rows = MusicNLU(), []
    for x in source:
        if x["intent"] != "play_music":
            continue
        annotated = re.findall(r"\[music_genre\s*:\s*([^\]]+)\]", x["annot_utt"])
        genres = [GENRES.get(words(v)) for v in annotated]
        if any(g is None for g in genres):
            continue
        expected = sorted(set(genres))
        text = unicodedata.normalize("NFC", x["utt"])
        predicted = sorted(model.parse(text)["hard_constraints"].get("genres", []))
        rows.append(dict(id=x["id"], expected=expected, predicted=predicted, correct=expected == predicted))
    positives = [r for r in rows if r["expected"]]
    tp = sum(len(set(r["expected"]) & set(r["predicted"])) for r in rows)
    fp = sum(len(set(r["predicted"]) - set(r["expected"])) for r in rows)
    fn = sum(len(set(r["expected"]) - set(r["predicted"])) for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    result = dict(source=f"Amazon MASSIVE 1.0 vi-VN {partition}, play_music; supported exact genre labels only",
                  n=len(rows), positive_n=len(positives), exact=sum(r["correct"] for r in rows),
                  micro=dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                             f1=2*precision*recall/(precision+recall) if precision+recall else 0),
                  positive_exact=sum(r["correct"] for r in positives), rows=rows)
    filename = "massive_genres.json" if partition == "test" else f"massive_genres_{partition}.json"
    (ROOT / "results/evaluation" / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("test", "dev", "train"), default="test")
    run(parser.parse_args().partition)
