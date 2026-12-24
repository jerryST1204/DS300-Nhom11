"""Compare saved M8 runs on the same Apple queries."""
import json

from experiments.dialogue.nct_holdout import ROOT, lines
from assistant.score_relevance import paired

OUT = ROOT / "assistant/results/evaluation"


def compare(first, repeat):
    if not first or [r["id"] for r in first] != [r["id"] for r in repeat]:
        raise ValueError("Runs must contain the same queries in the same order")
    if any(a["metrics"]["M7"] != b["metrics"]["M7"] for a, b in zip(first, repeat)):
        raise ValueError("Baseline changed between runs")
    return dict(n=len(first), baseline_unchanged=True,
                same_ndcg=sum(a["metrics"]["M8"]["ndcg10"] == b["metrics"]["M8"]["ndcg10"]
                              for a, b in zip(first, repeat)),
                same_fallback=sum(a["fallback"] == b["fallback"] for a, b in zip(first, repeat)),
                first_fallbacks=sum(bool(r["fallback"]) for r in first),
                repeat_fallbacks=sum(bool(r["fallback"]) for r in repeat),
                repeat_minus_first=paired([r["metrics"]["M8"]["ndcg10"] for r in repeat],
                                          [r["metrics"]["M8"]["ndcg10"] for r in first]))


if __name__ == "__main__":
    result = compare(lines(OUT / "external_artist.jsonl"), lines(OUT / "external_artist_repeat.jsonl"))
    (OUT / "external_artist_stability.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
