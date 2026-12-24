"""Recalculate registered bootstrap intervals without overwriting original summaries."""
import json
from pathlib import Path
from assistant.score_relevance import paired

ROOT = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation"


def main():
    output = {}
    for name, seed in (("hybrid_holdout_v1", 3010), ("llm_new_dev_v1", 3011),
                       ("llm_new_validation_v1", 3011), ("llm_new_holdout_v1", 3011)):
        path = ROOT / (name + ".jsonl")
        if not path.exists():
            raise FileNotFoundError(path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        metrics = [r["metrics"] for r in rows]
        baseline = [r["M7"]["ndcg10"] for r in metrics]
        output[name] = {"seed": seed, "comparisons": {}}
        for method in sorted({m for r in metrics for m in r}):
            pairs = [(r["M7"]["ndcg10"], r[method]["ndcg10"]) for r in metrics if method in r]
            output[name]["comparisons"][method] = paired([b for a,b in pairs], [a for a,b in pairs], seed)
    with (ROOT / "bootstrap_registered_v1.json").open("x", encoding="utf8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
