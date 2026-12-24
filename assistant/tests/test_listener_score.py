import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.dialogue import listener_study


class ListenerScoreTest(unittest.TestCase):
    def test_split_form_preserves_all_queries_without_repeating(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/processed").mkdir(parents=True)
            (root / "data/processed/tracks.csv").write_text(
                "track_id,title,artist,page_url\na,A,Artist,https://example.com/a\n", encoding="utf8")
            work = root / "study"
            work.mkdir()
            with (work / "ratings_template.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=("query_id", "track_id"))
                writer.writeheader()
                for q in ("q1", "q2", "q3"):
                    writer.writerow(dict(query_id=q, track_id="a"))
            queries = [dict(id=q, seeds=["a"]) for q in ("q1", "q2", "q3")]
            with patch.object(listener_study, "ROOT", root), patch.object(listener_study, "WORK", work), \
                    patch.object(listener_study, "lines", return_value=queries):
                listener_study.form(2)
                files = sorted(work.glob("listen_part_*.html"))
                self.assertEqual(len(files), 2)
                contents = [p.read_text(encoding="utf8") for p in files]
                for q in ("q1", "q2", "q3"):
                    self.assertEqual(sum(q in content for content in contents), 1)
                with self.assertRaises(FileExistsError):
                    listener_study.form(2)
                with self.assertRaises(ValueError):
                    listener_study.form(4)

    def test_blinded_partial_queries_and_multiple_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "key.json").write_text(json.dumps({"q": {"M6": ["a", "b"], "M7": ["a", "b"],
                                                            "M8": ["b", "a"]}}), encoding="utf8")
            paths = []
            for listener in ("L01", "L02"):
                path = root / (listener + ".csv")
                with path.open("w", encoding="utf8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=("listener", "query_id", "track_id", "rating"))
                    writer.writeheader()
                    for track, rating in (("a", 3), ("b", 0)):
                        writer.writerow(dict(listener=listener, query_id="q", track_id=track, rating=rating))
                paths.append(path)
            with patch.object(listener_study, "WORK", root):
                result = listener_study.score(paths)
                self.assertEqual(result["listeners"], 2)
                self.assertEqual(result["complete_listener_query_pairs"], 2)
                self.assertGreater(result["mean_ndcg10"]["M7"], result["mean_ndcg10"]["M8"])
                with self.assertRaises(ValueError):
                    listener_study.score([paths[0], paths[0]])
