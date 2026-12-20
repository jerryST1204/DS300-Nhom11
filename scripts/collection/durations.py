"""Collect missing duration metadata only, retaining the original Zing ID."""
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
from collect import ROOT, WORK, get, ident, lines


def fetch(row):
    tid = row["track_id"]
    try:
        page = get(row["page_url"].replace("://zing", "://m.zing"))
        for tag in BeautifulSoup(page.content, "html.parser").select('script[type="application/ld+json"]'):
            data = json.loads(tag.string, strict=False)
            if not isinstance(data, dict) or ident(data.get("url", "")) != tid:
                continue
            match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", data.get("duration") or "")
            if match:
                h, m, s = map(int, match.groups("0"))
                return tid, 3600*h + 60*m + s
    except (OSError, ValueError, TypeError) as exc:
        if isinstance(exc, PermissionError):
            raise
    return tid, 0


if __name__ == "__main__":
    path = WORK / "durations.jsonl"
    done = {r["track_id"] for r in lines(path) if r["seconds"]}
    with (ROOT / "reports/review/duration_candidates.csv").open(encoding="utf8") as f:
        done.update(r["track_id"] for r in csv.DictReader(f))
    with (ROOT / "data/processed/tracks.csv").open(encoding="utf8") as f:
        todo = [r for r in csv.DictReader(f) if r["duration"] in ("", "0") and r["page_url"] and r["track_id"] not in done]
    with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(3) as pool:
        for n, (tid, seconds) in enumerate(pool.map(fetch, todo), 1):
            print(json.dumps(dict(track_id=tid, seconds=seconds)), file=out, flush=True)
            if n % 500 == 0:
                print(n, len(todo), flush=True)
