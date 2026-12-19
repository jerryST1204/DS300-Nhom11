"""Export UTF-8 BOM copies for opening CSV files in Excel."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "exports" / "excel_csv")
    args = parser.parse_args()
    files = sorted(p for folder in ("data", "reports") for p in (ROOT / folder).rglob("*.csv"))
    for source in files:
        target = args.out / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes().decode("utf-8-sig").encode("utf-8-sig"))
        print(target)
    print(f"Exported {len(files)} CSV files.")


if __name__ == "__main__":
    main()
