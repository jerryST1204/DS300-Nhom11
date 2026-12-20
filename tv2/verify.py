"""Kiểm tra hồ sơ V6 đã lưu. Không gọi mô hình hay chấm lại Test."""
import hashlib
import json
from zipfile import ZipFile

from tv2.final_eval import (CHECKPOINT, LOCK, LOCK_HASH, NAMES, RESULT, ROOT,
                            TEST_DIR, TV2, digest, selected_settings)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_settings():
    require(digest(LOCK) == LOCK_HASH.read_text().strip(), "Configuration mismatch")
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    require(digest(CHECKPOINT) == frozen["checkpoint_sha256"], "M4 checkpoint mismatch")
    require(digest(ROOT / "data/manifest.json") == frozen["sha256"]["data/manifest.json"],
            "V6 manifest changed. Check the dataset version before using this model.")
    return frozen["settings"]


def verify():
    settings = frozen_settings()
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    result = json.loads(RESULT.read_text(encoding="utf8"))
    with ZipFile(TEST_DIR / "source.zip") as archive:
        for name, expected in frozen["sha256"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == expected, name)
    require(result["config_sha256"] == digest(LOCK), "Test/config mismatch")
    require(result["scored_utc"] > frozen["locked_utc"], "Check lock time")
    require(result["split"] == "test" and result["data_commit"] == frozen["data_commit"],
            "Test dataset mismatch")
    reports = {n: json.loads((TV2 / "results/validation" / f"{n}_validation.json")
                              .read_text(encoding="utf8")) for n in NAMES}
    chosen = selected_settings(reports)
    chosen["m4"]["checkpoint"] = settings["m4"]["checkpoint"]
    require(chosen == settings, "Validation selection differs from frozen settings")
    metrics = result["metrics"]
    require(set(metrics) == set(NAMES), "Incomplete Test report")
    for name, row in metrics.items():
        require(row["queries"] == 158 and row["catalog_size"] == 30633, name)
    for key in ("recall@100", "unique_tracks@100"):
        require(metrics["m5"][key] == metrics["m6"][key], key)
    # Đối chiếu các ô trong bảng Markdown với số liệu đã lưu, kể cả latency.
    for label, folder in (("TEST", TEST_DIR), ("VALIDATION", TV2 / "results/validation")):
        lines = (folder / f"{label}.md").read_text(encoding="utf8").splitlines()
        rows = [line.split("|")[1:-1] for line in lines if line.startswith("| M")]
        keys = ("recall@100", "recall@10", "ndcg@10", "hit_rate@10",
                "catalog_coverage@100", "mean_latency_ms")
        formats = (".2%", ".2%", ".4f", ".2%", ".2%", ".3f")
        for name, row in zip(NAMES, rows, strict=True):
            require(row[0].strip().startswith(name.upper() + " "), name)
            report = metrics[name] if label == "TEST" else reports[name]["metrics"]
            for key, fmt, cell in zip(keys, formats, row[1:], strict=True):
                require(format(report[key], fmt) == cell.strip().strip("*").replace(",", "."),
                        f"{label} {name} {key}")
    print("PASS: V6 manifest, archived source, locked M4, selected settings, report tables")


if __name__ == "__main__":
    verify()
