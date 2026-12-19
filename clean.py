"""Keep only tracks with non-empty lyrics in the Zing MP3 datasets."""

import argparse
import csv
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "dataMP"
CSV_FILENAME = "zingmp3_lyrics.csv"
JSONL_FILENAME = "zingmp3_lyrics.jsonl"


def _clean_output_path(input_path):
    return input_path.with_name(
        f"{input_path.stem}_clean{input_path.suffix}"
    )


def clean_csv(input_path, output_path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("CSV input and output paths must be different.")

    kept = 0
    total = 0
    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if reader.fieldnames is None or "lyrics_text" not in reader.fieldnames:
            raise ValueError(f"CSV is missing the lyrics_text column: {input_path}")

        with output_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for record in reader:
                total += 1
                if (record.get("lyrics_text") or "").strip():
                    writer.writerow(record)
                    kept += 1

    print(f"CSV: kept {kept} of {total} tracks -> {output_path}")
    return kept, total


def _has_jsonl_lyrics(record, line_number, input_path):
    sentences = record.get("lyrics_sentences", [])
    if not isinstance(sentences, list):
        raise ValueError(
            f"Invalid lyrics_sentences at line {line_number} in {input_path}"
        )

    for sentence in sentences:
        if not isinstance(sentence, dict):
            raise ValueError(
                f"Invalid lyric sentence at line {line_number} in {input_path}"
            )
        words = sentence.get("words", [])
        if not isinstance(words, list):
            raise ValueError(
                f"Invalid lyric words at line {line_number} in {input_path}"
            )
        for word in words:
            if not isinstance(word, dict) or not isinstance(
                word.get("data"), str
            ):
                raise ValueError(
                    f"Invalid lyric word at line {line_number} in {input_path}"
                )
            if word["data"].strip():
                return True
    return False


def clean_jsonl(input_path, output_path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("JSONL input and output paths must be different.")

    kept = 0
    total = 0
    with input_path.open("r", encoding="utf-8") as source_file:
        with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for line_number, line in enumerate(source_file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number} in {input_path}"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object at line {line_number} "
                        f"in {input_path}"
                    )

                total += 1
                if _has_jsonl_lyrics(record, line_number, input_path):
                    output_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    kept += 1

    print(f"JSONL: kept {kept} of {total} tracks -> {output_path}")
    return kept, total


def main():
    parser = argparse.ArgumentParser(
        description="Remove tracks that do not have lyrics from the Zing MP3 datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing the Zing MP3 CSV and JSONL files.",
    )
    args = parser.parse_args()

    csv_input = args.data_dir / CSV_FILENAME
    jsonl_input = args.data_dir / JSONL_FILENAME
    clean_csv(csv_input, _clean_output_path(csv_input))
    clean_jsonl(jsonl_input, _clean_output_path(jsonl_input))


if __name__ == "__main__":
    main()