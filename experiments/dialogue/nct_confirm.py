"""Confirm seed-aware reranking on new NCT pages excluded from earlier samples."""
import argparse
from pathlib import Path

from experiments.dialogue import nct_external_v3 as v

v.EXTRA_PREVIOUS = (v.h.OUT,)
v.h.OUT = v.h.ROOT / "source/nct_holdout_confirm"
v.SEED = "ds300-nct-confirm-1"
v.PAGES = (1,)
v.h.GENRES = ("indie-moi", "bluesjazz-moi", "remix-viet-moi", "khong-loi-moi", "nhac-phim-moi",
              "cach-mang-moi", "thieu-nhi-moi", "the-loai-khac-moi", "rock-moi", "country-moi",
              "electronicadance-moi", "au-my-khac-moi", "nhac-han-moi", "nhac-hoa-moi")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "collect", "freeze", "evaluate", "score"))
    action = p.parse_args().action
    if action == "plan":
        v.plan()
    elif action == "collect":
        v.h.collect()
    elif action == "freeze":
        v.freeze()
    else:
        from experiments.dialogue import nct_evaluate as e
        e.OUT = v.h.OUT
        e.DEST = (Path(__file__).resolve().parents[2] / "assistant") / "results/evaluation/nct_confirm.jsonl"
        e.run(0) if action == "evaluate" else e.score()
