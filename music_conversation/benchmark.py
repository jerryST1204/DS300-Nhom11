"""Evaluate manually specified Vietnamese query labels. Split by scenario family."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter
from music_conversation.nlu import words
from music_conversation.seeds import SeedFinder

ROOT = Path(__file__).resolve().parent
# Fixed before evaluating. Families, rather than individual paraphrases, are disjoint.
SPLITS = {
    "dev": ("language", "genre", "negation", "year", "mood", "context", "artist"),
    "validation": ("mixed", "version", "context2", "combo2", "operation"),
    "holdout": ("title", "conflict", "slang"),
}


def cases(split):
    for filename in ("benchmark.tsv", "benchmark_extra.tsv"):
        with (ROOT / "tests" / filename).open(encoding="utf-8-sig") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                family, query, labels = line.strip().split("|")
                if family in SPLITS[split]:
                    yield family, query, labels


def evaluate(finder, query, labels, *, partial=False):
    q = finder.parse(query)
    fields = {}
    for prefix, key in (("H", "hard_constraints"), ("S", "soft_preferences")):
        fields.update({prefix+"."+k: v for k, v in q[key].items() if v != []})
    fields["T"] = q["titles"]
    fields["Q"] = q["controls"].get("quantity")
    fields["X"] = "conflict" if q["conflicts"] else None
    expected = {}
    for label in labels.split(";"):
        key, value = label.split("=", 1)
        expected[key] = value
    if expected.get("X") == "conflict":
        return {} if q["conflicts"] else {"X": dict(expected="conflict", actual=None)}
    def normalize(value):
        if isinstance(value, list):
            return sorted(words(str(v)) for v in value)
        return words(str(value)) if value is not None else ""
    errors = {}
    for key, value in expected.items():
        actual = fields.get(key)
        want = value.split(",") if key != "Q" and key != "X" else value
        if key == "T":
            ok = bool(set(normalize(actual)) & set(normalize(want)))
        elif isinstance(actual, int):
            ok = str(actual) == value
        elif isinstance(want, list):
            ok = normalize(actual or []) == normalize(want)
        else:
            ok = normalize(actual) == normalize(want)
        if not ok:
            errors[key] = dict(expected=value, actual=actual)
    # Unexpected hard/soft constraints change behavior and are also counted.
    for key, value in fields.items():
        if partial:
            continue
        if key.startswith(("H.", "S.")) and key not in expected and value:
            errors[key] = dict(expected=None, actual=value)
    if q["conflicts"] and "X" not in expected:
        errors["X"] = dict(expected=None, actual=q["conflicts"])
    return errors


def run(split, finder):
    rows = []
    for family, query, labels in cases(split):
        start = perf_counter()
        errors = evaluate(finder, query, labels)
        rows.append(dict(family=family, query=query, expected=labels, errors=errors,
                         ms=round((perf_counter()-start)*1000, 3)))
    by_family = {}
    for row in rows:
        c = by_family.setdefault(row["family"], Counter())
        c["total"] += 1
        c["pass"] += not bool(row["errors"])
    return dict(split=split, total=len(rows), passed=sum(not r["errors"] for r in rows),
                families=by_family, cases=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = run(args.split, SeedFinder())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != "cases"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

