"""Kiểm tra hồ sơ V6 đã lưu. Không gọi mô hình hay chấm lại Test."""
import hashlib
import json
import re
from zipfile import ZipFile

from music_recommendation.final_eval import (CHECKPOINT, LOCK, LOCK_HASH, NAMES, RESULT, ROOT,
                            TEST_DIR, TV2, digest, selected_settings)

# TV1 27a0b04: đối chiếu từng dòng với 419148d, chỉ genre, release_year
# và hai cột nguồn thay đổi. Không sửa manifest trong cấu hình Test đã khóa.
TV1_METADATA_MANIFEST = "c2a27c81640d98c8e5d66163fb1f03f195267eb58337af9d04550fb9ba4ccaf0"
TV1_METADATA_COMMIT = "27a0b04cd384204937f8e99f1ec8f117922d6737"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest(path, original_hash):
    actual = digest(path)
    require(actual in (original_hash, TV1_METADATA_MANIFEST),
            "Unknown V6 manifest. Check the dataset version before using this model.")
    hashes = json.loads(path.read_text(encoding="utf8"))["sha256"]
    for name, expected in hashes.items():
        with (path.parent.parent / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                    f"Data mismatch: {name}")
    return actual


def validation_source():
    """Xác định bản dữ liệu theo manifest, kể cả khi giải nén không có Git."""
    require(digest(LOCK) == LOCK_HASH.read_text().strip(), "Configuration mismatch")
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    original = frozen["sha256"]["data/manifest.json"]
    actual = check_manifest(ROOT / "data/manifest.json", original)
    commit = frozen["data_commit"] if actual == original else TV1_METADATA_COMMIT
    return {"data_commit": commit, "manifest_sha256": actual}


def frozen_settings():
    require(digest(LOCK) == LOCK_HASH.read_text().strip(), "Configuration mismatch")
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Restore the original locked M4 weights from the TV2 package: {CHECKPOINT}")
    require(digest(CHECKPOINT) == frozen["checkpoint_sha256"], "M4 checkpoint mismatch")
    check_manifest(ROOT / "data/manifest.json", frozen["sha256"]["data/manifest.json"])
    return frozen["settings"]


def check_metadata_report(settings, reports):
    folder = TV2 / "results/metadata"
    report = json.loads((folder / "validation.json").read_text(encoding="utf8"))
    require(report["split"] == "val" and report["dataset"] == "V6 Full"
            and report["data_commit"] == TV1_METADATA_COMMIT
            and report["manifest_sha256"] == TV1_METADATA_MANIFEST, "Unexpected metadata dataset")
    require(report["m3_base"] == settings["m3"]["best_features"]
            and report["rrf_k"] == settings["m5"]["best_k"]
            and report["lambda"] == settings["m6"]["lambda"], "Hybrid configuration mismatch")
    training = report["m4_training"]
    require(digest(folder / training["checkpoint"]) == training["checkpoint_sha256"],
            "Metadata M4 checkpoint mismatch")
    metrics = report["metrics"]
    best = max(training["trials"], key=lambda epoch: training["trials"][epoch]["recall@100"])
    require(int(best) == training["best_epoch"] and training["trials"][best]
            == training["metrics"] == metrics["m4+genre+release_year"], "Metadata M4 selection")
    for name in ("m3", "m4", "m5", "m6"):
        for key, value in reports[name]["metrics"].items():
            if key != "mean_latency_ms":
                require(abs(metrics[name][key] - value) <= 1e-9, f"Baseline mismatch: {name} {key}")
    for name, row in metrics.items():
        require(row["queries"] == 341 and row["catalog_size"] == 30633, name)
    for suffix in ("", "+m3", "+m4", "+both"):
        for key in ("recall@100", "unique_tracks@100"):
            require(metrics["m5" + suffix][key] == metrics["m6" + suffix][key],
                    f"Metadata MMR mismatch: {suffix} {key}")
    lines = (folder / "README.md").read_text(encoding="utf8").splitlines()
    rows = [line.split("|")[2:-1] for line in lines if re.match(r"^\| M[3-6] ", line)]
    names = ("m3", "m3+genre", "m3+release_year", "m3+genre+release_year", "m4",
             "m4+genre+release_year", "m5", "m5+m4", "m6", "m6+m3", "m6+m4", "m6+both")
    keys = ("recall@100", "ndcg@10", "hit_rate@10", "catalog_coverage@100")
    for name, cells in zip(names, rows, strict=True):
        for key, cell in zip(keys, cells, strict=True):
            expected = format(metrics[name][key], ".4f" if key == "ndcg@10" else ".2%")
            require(expected == cell.strip().strip("*").replace(",", "."), f"Metadata {name} {key}")


def check_replay():
    folder = TV2 / "results/studies"
    replay = json.loads((folder / "recheck.json").read_text(encoding="utf8"))
    archive = folder / "source.zip"
    require(replay["split"] == "val" and replay["paired"]["queries"] == 341, "Replay split")
    require(digest(archive) == replay["archive_sha256"], "Replay archive mismatch")
    with ZipFile(archive) as z:
        for name, expected in replay["runtime"]["source_sha256"].items():
            raw = z.read(name)
            require(hashlib.sha256(raw).hexdigest() == expected, name)
            # The archived replay uses the original package name. Verify the
            # current source after undoing that mechanical rename.
            current_name = name.replace("tv2/", "music_recommendation/", 1)
            current = (ROOT / current_name).read_bytes().replace(b"\r\n", b"\n")
            if current_name == "music_recommendation/verify.py":
                # Normalize only this verification block to its archived form.
                start = current.index(b"            # The archived replay")
                end = current.index(b"\n    weights =", start)
                archived = raw.replace(b"\r\n", b"\n")
                old_start = archived.index(b"            require(raw.replace", archived.index(b"def check_replay"))
                old_end = archived.index(b"\n    weights =", old_start)
                current = current[:start] + archived[old_start:old_end] + current[end:]
            current = current.replace(b"music_recommendation", b"tv2").replace(b"music_conversation", b"tv3")
            require(raw.replace(b"\r\n", b"\n") == current,
                    f"Source changed since replay: {current_name}")
    weights = json.loads((folder / "weights.json").read_text(encoding="utf8"))
    for key in ("genre", "release_year"):
        require(digest(folder / weights[key]["file"]) == weights[key]["sha256"], key)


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
    check_metadata_report(settings, reports)
    check_replay()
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
    # Bảng LaTeX dùng phần trăm không kèm dấu % và in đậm các ô tốt nhất.
    tex = (TV2 / "docs/report_tv2.tex").read_text(encoding="utf8")
    rows = [line.rstrip("\\ ").split("&") for line in tex.splitlines()
            if re.match(r"^M[0-6] .* & ", line)]
    for name, row in zip(NAMES, rows, strict=True):
        require(row[0].startswith(name.upper() + " "), f"ACL row {name}")
        for key, fmt, cell in zip(keys, formats, row[1:], strict=True):
            value = cell.strip().removeprefix(r"\textbf{").removesuffix("}").replace(",", ".")
            require(value == format(metrics[name][key], fmt).rstrip("%"), f"ACL {name} {key}")
    bib = (TV2 / "docs/tv2.bib").read_text(encoding="utf8")
    citations = set(re.findall(r"\\citep\{([^}]+)\}", tex))
    require(citations and citations <= set(re.findall(r"@\w+\{([^,]+),", bib)), "ACL citations")
    print("PASS: V6 manifest, archived source, locked M4, selected settings, tables, ACL, metadata")


if __name__ == "__main__":
    verify()
