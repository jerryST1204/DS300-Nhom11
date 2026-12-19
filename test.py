import argparse
import csv
import re
import shutil
import time
from pathlib import Path

import audioread
import librosa
import numpy as np
import requests
from librosa.util.exceptions import ParameterError
from zingmp3_api import ZingMp3


ROOT_DIR = Path(__file__).resolve().parent
INPUT_CSV = ROOT_DIR / "dataMP" / "zingmp3_lyrics_clean.csv"
OUTPUT_CSV = ROOT_DIR / "SongFeatures.csv"
VIP_SKIPPED_FILE = ROOT_DIR / "SongFeatures.vip-skipped.txt"
AUDIO_DIR = ROOT_DIR / "audio"
API_DELAY_SECONDS = 0.5
API_RETRIES = 3
RETRY_BACKOFF_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 60
DEFAULT_MIN_FREE_GB = 2.0
SONGS_PER_AUDIO_PART = 1000
_last_api_request_at = None

FEATURE_COLUMNS = (
    ["tempo"]
    + [f"chroma_{index:02d}" for index in range(1, 13)]
    + [f"mfcc_{index:02d}" for index in range(1, 14)]
    + ["spectral_centroid", "zero_crossing_rate"]
)
OUTPUT_COLUMNS = [
    "zing_song_id",
    "zing_title",
    "zing_artists",
    "source_keys",
    "spotify_track_ids",
    "spotify_track_names",
    "audio_file",
    "duration_seconds",
    "sample_rate",
    "status",
    "error",
] + FEATURE_COLUMNS


class AudioDecodeError(RuntimeError):
    pass


class VipOnlyError(RuntimeError):
    pass


def _contains_vip_only_message(value):
    if isinstance(value, str):
        return "chỉ dành cho tài khoản vip" in value.casefold()
    if isinstance(value, dict):
        return any(_contains_vip_only_message(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_vip_only_message(item) for item in value)
    return False


def _unique_values(records, field):
    values = dict.fromkeys(
        value.strip()
        for record in records
        if (value := record.get(field, "").strip())
    )
    return "; ".join(values)


def _load_songs(input_path):
    songs_by_id = {}
    skipped_rows = []
    required_columns = {
        "status",
        "zing_song_id",
        "zing_title",
        "zing_artists",
        "source_key",
        "spotify_track_id",
        "spotify_track_name",
    }

    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Input CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        for source in reader:
            song_id = (source.get("zing_song_id") or "").strip()
            if source.get("status") != "success" or not song_id:
                skipped_rows.append(source)
                continue
            songs_by_id.setdefault(song_id, []).append(source)

    return songs_by_id, skipped_rows


def _audio_path(song_id, title):
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", title)
    safe_title = re.sub(r"\s+", "_", safe_title).strip(" ._")
    safe_title = safe_title[:70].rstrip(" ._") or "untitled"
    return AUDIO_DIR / f"{song_id}__{safe_title}.mp3"


def _audio_part_path(audio_path, success_number):
    if success_number < 1:
        raise ValueError("success_number must be at least one.")
    part_number = (success_number - 1) // SONGS_PER_AUDIO_PART + 1
    return AUDIO_DIR / f"SongPart{part_number}" / audio_path.name


def _move_audio_to_part(audio_path, success_number):
    part_path = _audio_part_path(audio_path, success_number)
    if audio_path.resolve() == part_path.resolve():
        return part_path

    part_path.parent.mkdir(parents=True, exist_ok=True)
    if part_path.exists():
        raise FileExistsError(f"Audio file already exists: {part_path}")
    audio_path.replace(part_path)
    return part_path


def _wait_for_api_slot():
    global _last_api_request_at
    if _last_api_request_at is not None:
        elapsed = time.monotonic() - _last_api_request_at
        if elapsed < API_DELAY_SECONDS:
            time.sleep(API_DELAY_SECONDS - elapsed)
    _last_api_request_at = time.monotonic()


def _retry_delay(attempt, error=None):
    response = getattr(error, "response", None)
    retry_after = response.headers.get("Retry-After") if response else None
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), 60.0)
        except ValueError:
            pass
    return RETRY_BACKOFF_SECONDS * (2**attempt)


def _is_retryable_request_error(error):
    if not isinstance(error, requests.HTTPError):
        return True
    response = getattr(error, "response", None)
    if response is None:
        return True
    status_code = response.status_code
    return status_code in {408, 425, 429} or 500 <= status_code < 600


def _get_song_data(song_id):
    for attempt in range(API_RETRIES):
        _wait_for_api_slot()
        ZingMp3.CTIME = str(int(time.time()))
        try:
            result = ZingMp3.get_song(song_id)
        except requests.RequestException as error:
            if attempt == API_RETRIES - 1 or not _is_retryable_request_error(error):
                raise
            time.sleep(_retry_delay(attempt, error))
            continue

        if not isinstance(result, dict):
            raise RuntimeError("Zing MP3 returned an unexpected response.")
        if _contains_vip_only_message(result):
            raise VipOnlyError("Song is restricted to VIP accounts.")
        if result.get("err") == 0:
            data = result.get("data")
            if not isinstance(data, dict):
                raise RuntimeError("Zing MP3 response has no data object.")
            return data
        if result.get("err") != -104:
            raise RuntimeError(
                f"Zing MP3 error {result.get('err')}: "
                f"{result.get('msg', '')}"
            )
        if attempt < API_RETRIES - 1:
            time.sleep(_retry_delay(attempt))

    raise RuntimeError("Zing MP3 request failed after all retry attempts.")


def _ensure_free_space(directory, min_free_bytes):
    if min_free_bytes <= 0:
        return
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < min_free_bytes:
        raise OSError(
            f"Pausing to protect disk space: "
            f"{free_bytes / (1024 ** 3):.2f} GB free; "
            f"minimum is {min_free_bytes / (1024 ** 3):.2f} GB."
        )


def _download_audio(song_id, audio_path, min_free_bytes):
    if audio_path.is_file() and audio_path.stat().st_size > 0:
        return

    _ensure_free_space(audio_path.parent, min_free_bytes)
    data = _get_song_data(song_id)
    if not isinstance(data, dict):
        raise RuntimeError("Zing MP3 response has no data object.")
    audio_url = data.get("128")
    if not isinstance(audio_url, str) or not audio_url.strip():
        raise RuntimeError("Zing MP3 response has no 128 kbps audio URL.")

    temporary_path = audio_path.with_suffix(".mp3.part")
    try:
        for attempt in range(API_RETRIES):
            try:
                _ensure_free_space(audio_path.parent, min_free_bytes)
                with requests.get(
                    audio_url,
                    stream=True,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get(
                        "Content-Type",
                        "",
                    ).lower()
                    if (
                        "text/html" in content_type
                        or "application/json" in content_type
                    ):
                        raise ValueError(
                            "Audio URL returned unexpected content type: "
                            f"{content_type}"
                        )
                    with temporary_path.open("wb") as audio_file:
                        for chunk in response.iter_content(
                            chunk_size=1024 * 1024
                        ):
                            if chunk:
                                _ensure_free_space(
                                    audio_path.parent,
                                    min_free_bytes,
                                )
                                audio_file.write(chunk)
                break
            except requests.RequestException as error:
                if (
                    attempt == API_RETRIES - 1
                    or not _is_retryable_request_error(error)
                ):
                    raise
                time.sleep(_retry_delay(attempt, error))

        if temporary_path.stat().st_size == 0:
            raise ValueError("Downloaded audio file is empty.")
        temporary_path.replace(audio_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_audio(audio_path):
    try:
        audio, sample_rate = librosa.load(audio_path, sr=22050, mono=True)
    except (
        audioread.NoBackendError,
        EOFError,
        OSError,
        ParameterError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise AudioDecodeError(f"Could not decode audio: {error}") from error
    if audio.size == 0:
        raise AudioDecodeError("Audio file contains no samples.")
    return audio, sample_rate


def _extract_features(audio, sample_rate):
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate).mean(axis=1)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13,
    ).mean(axis=1)
    tempo = np.asarray(librosa.feature.tempo(y=audio, sr=sample_rate)).mean()
    spectral_centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate,
    ).mean()
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=audio).mean()

    features = {
        "tempo": float(tempo),
        "spectral_centroid": float(spectral_centroid),
        "zero_crossing_rate": float(zero_crossing_rate),
    }
    features.update(
        {
            f"chroma_{index:02d}": float(value)
            for index, value in enumerate(chroma, start=1)
        }
    )
    features.update(
        {
            f"mfcc_{index:02d}": float(value)
            for index, value in enumerate(mfcc, start=1)
        }
    )
    return features


def _make_record(song_id, sources, status, error=""):
    first_source = sources[0] if sources else {}
    return {
        "zing_song_id": song_id,
        "zing_title": first_source.get("zing_title", ""),
        "zing_artists": first_source.get("zing_artists", ""),
        "source_keys": _unique_values(sources, "source_key"),
        "spotify_track_ids": _unique_values(sources, "spotify_track_id"),
        "spotify_track_names": _unique_values(sources, "spotify_track_name"),
        "audio_file": "",
        "duration_seconds": "",
        "sample_rate": "",
        "status": status,
        "error": error,
    }


def _process_song(song_id, sources, min_free_bytes):
    record = _make_record(song_id, sources, "error")
    audio_path = _audio_path(song_id, record["zing_title"])
    record["audio_file"] = str(audio_path.relative_to(ROOT_DIR))

    try:
        _download_audio(song_id, audio_path, min_free_bytes)
        try:
            audio, sample_rate = _load_audio(audio_path)
        except AudioDecodeError as first_error:
            print(f"Invalid cached/downloaded audio for {song_id}; fetching again.")
            if audio_path.exists():
                audio_path.unlink()
            _download_audio(song_id, audio_path, min_free_bytes)
            try:
                audio, sample_rate = _load_audio(audio_path)
            except AudioDecodeError as second_error:
                if audio_path.exists():
                    audio_path.unlink()
                raise AudioDecodeError(
                    f"Audio still cannot be decoded after redownload: "
                    f"{second_error}"
                ) from first_error

        features = _extract_features(audio, sample_rate)
    except VipOnlyError:
        raise
    except (
        AudioDecodeError,
        KeyError,
        OSError,
        requests.RequestException,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        if _contains_vip_only_message(str(error)):
            raise VipOnlyError("Song is restricted to VIP accounts.") from error
        record["error"] = f"{type(error).__name__}: {error}"
        print(f"Failed {song_id}: {record['error']}")
        return record

    record.update(features)
    record["duration_seconds"] = round(len(audio) / sample_rate, 3)
    record["sample_rate"] = sample_rate
    record["status"] = "success"
    return record


def _load_completed(output_path):
    completed = {}
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return completed

    with output_path.open("r", encoding="utf-8-sig", newline="") as output_file:
        reader = csv.DictReader(output_file)
        if reader.fieldnames is None:
            return completed
        missing_columns = set(OUTPUT_COLUMNS).difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                "Existing feature CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        for record in reader:
            song_id = (record.get("zing_song_id") or "").strip()
            audio_file = (record.get("audio_file") or "").strip()
            audio_path = ROOT_DIR / audio_file if audio_file else None
            if (
                song_id
                and record.get("status") == "success"
                and audio_path is not None
                and audio_path.is_file()
                and audio_path.stat().st_size > 0
            ):
                completed[song_id] = {
                    column: record.get(column, "") or ""
                    for column in OUTPUT_COLUMNS
                }

    return completed


def _write_completed_checkpoint(output_path, completed):
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=OUTPUT_COLUMNS,
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(completed.values())
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _organize_completed(completed, output_path):
    moved_files = []
    try:
        for success_number, record in enumerate(completed.values(), start=1):
            audio_path = ROOT_DIR / record["audio_file"]
            part_path = _move_audio_to_part(audio_path, success_number)
            if audio_path != part_path:
                moved_files.append(
                    (audio_path, part_path, record, record["audio_file"])
                )
                record["audio_file"] = str(part_path.relative_to(ROOT_DIR))

        _write_completed_checkpoint(output_path, completed)
    except Exception:
        for audio_path, part_path, record, original_audio_file in reversed(
            moved_files
        ):
            if part_path.exists() and not audio_path.exists():
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                part_path.replace(audio_path)
            record["audio_file"] = original_audio_file
        raise


def _write_vip_skips(skipped_ids):
    temporary_path = VIP_SKIPPED_FILE.with_suffix(
        VIP_SKIPPED_FILE.suffix + ".tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            for song_id in sorted(skipped_ids):
                file.write(f"{song_id}\n")
        try:
            temporary_path.replace(VIP_SKIPPED_FILE)
        except PermissionError:
            existing_ids = set()
            needs_separator = False
            if VIP_SKIPPED_FILE.is_file():
                with VIP_SKIPPED_FILE.open("r", encoding="utf-8") as file:
                    contents = file.read()
                    existing_ids.update(
                        line.strip()
                        for line in contents.splitlines()
                        if line.strip()
                    )
                    needs_separator = bool(
                        contents and not contents.endswith("\n")
                    )

            new_ids = sorted(skipped_ids - existing_ids)
            if new_ids:
                try:
                    with VIP_SKIPPED_FILE.open(
                        "a", encoding="utf-8", newline="\n"
                    ) as file:
                        if needs_separator:
                            file.write("\n")
                        for song_id in new_ids:
                            file.write(f"{song_id}\n")
                except PermissionError as error:
                    raise PermissionError(
                        f"Cannot update {VIP_SKIPPED_FILE}. Close any "
                        "application using that file and rerun the script."
                    ) from error
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_vip_skips(output_path):
    skipped_ids = set()
    if VIP_SKIPPED_FILE.is_file():
        with VIP_SKIPPED_FILE.open("r", encoding="utf-8") as file:
            skipped_ids.update(
                line.strip() for line in file if line.strip()
            )

    if output_path.is_file() and output_path.stat().st_size > 0:
        with output_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if {"zing_song_id", "error"}.issubset(reader.fieldnames or []):
                for record in reader:
                    song_id = (record.get("zing_song_id") or "").strip()
                    if song_id and _contains_vip_only_message(
                        record.get("error", "")
                    ):
                        skipped_ids.add(song_id)

    if skipped_ids:
        _write_vip_skips(skipped_ids)
    return skipped_ids


def main():
    parser = argparse.ArgumentParser(
        description="Download Zing MP3 audio and calculate full-track features."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum pending songs to process this run; 0 means all.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help="Pause before downloads if free disk space drops below this value; "
        "0 disables the safety check.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater.")
    if args.min_free_gb < 0:
        parser.error("--min-free-gb must be zero or greater.")

    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")
    if INPUT_CSV.resolve() == OUTPUT_CSV.resolve():
        raise ValueError("Input and output CSV paths must be different.")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    songs_by_id, skipped_rows = _load_songs(INPUT_CSV)
    vip_skipped_ids = _load_vip_skips(OUTPUT_CSV)
    completed = {
        song_id: record
        for song_id, record in _load_completed(OUTPUT_CSV).items()
        if song_id in songs_by_id
    }
    _organize_completed(completed, OUTPUT_CSV)

    total_songs = len(songs_by_id)
    known_vip_skips = set(songs_by_id).intersection(vip_skipped_ids)
    all_pending_songs = [
        (song_id, sources)
        for song_id, sources in songs_by_id.items()
        if song_id not in completed and song_id not in vip_skipped_ids
    ]
    pending_songs = (
        all_pending_songs[:args.limit] if args.limit else all_pending_songs
    )
    min_free_bytes = int(args.min_free_gb * (1024**3))
    success_count = len(completed)
    error_count = 0
    vip_skipped_count = len(known_vip_skips)

    free_gb = shutil.disk_usage(AUDIO_DIR).free / (1024**3)
    print(
        f"Resuming: {len(completed)} previously completed; "
        f"{vip_skipped_count} VIP-only tracks excluded; "
        f"{len(all_pending_songs)} remaining; "
        f"{free_gb:.2f} GB free on the audio drive."
    )

    paused_for_space = False
    with OUTPUT_CSV.open("a", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=OUTPUT_COLUMNS,
            extrasaction="raise",
        )

        for source in skipped_rows:
            writer.writerow(
                _make_record(
                    (source.get("zing_song_id") or "").strip(),
                    [source],
                    "skipped",
                    f"Input row status was {source.get('status')!r} "
                    "or zing_song_id was missing.",
                )
            )
        output_file.flush()

        for index, (song_id, sources) in enumerate(pending_songs, start=1):
            audio_path = _audio_path(song_id, sources[0].get("zing_title", ""))
            if (
                not audio_path.is_file()
                and min_free_bytes > 0
                and shutil.disk_usage(AUDIO_DIR).free < min_free_bytes
            ):
                print(
                    "Paused before downloading because free space is below "
                    f"{args.min_free_gb:.2f} GB. Free space, then rerun."
                )
                paused_for_space = True
                break

            try:
                record = _process_song(song_id, sources, min_free_bytes)
            except VipOnlyError:
                vip_skipped_ids.add(song_id)
                _write_vip_skips(vip_skipped_ids)
                vip_skipped_count += 1
                print(
                    f"Skipped VIP-only track {song_id}; "
                    "it was not written to SongFeatures.csv."
                )
                if index % 25 == 0 or index == len(pending_songs):
                    print(
                        f"Processed {len(completed) + index}/{total_songs} "
                        f"unique songs (success: {success_count}, "
                        f"errors: {error_count}, VIP skipped: "
                        f"{vip_skipped_count}; free: "
                        f"{shutil.disk_usage(AUDIO_DIR).free / (1024**3):.2f} GB)."
                    )
                continue

            if record["status"] == "success":
                audio_path = ROOT_DIR / record["audio_file"]
                part_path = _move_audio_to_part(audio_path, success_count + 1)
                record["audio_file"] = str(part_path.relative_to(ROOT_DIR))
                success_count += 1
            else:
                error_count += 1
                if "Pausing to protect disk space" in record["error"]:
                    paused_for_space = True

            writer.writerow(record)
            output_file.flush()

            if index % 25 == 0 or index == len(pending_songs):
                print(
                    f"Processed {len(completed) + index}/{total_songs} unique songs "
                    f"(success: {success_count}, errors: {error_count}; "
                    f"free: {shutil.disk_usage(AUDIO_DIR).free / (1024**3):.2f} GB)."
                )
            if paused_for_space:
                break

    print(f"Saved feature rows to: {OUTPUT_CSV}")
    print(f"Audio files are in: {AUDIO_DIR}")
    print(
        f"Unique songs: {total_songs}; resumed: {len(completed)}; "
        f"skipped input rows: {len(skipped_rows)}; "
        f"successes: {success_count}; errors this run: {error_count}; "
        f"VIP skipped: {vip_skipped_count}; "
        f"remaining: {total_songs - success_count - vip_skipped_count}."
    )
    if paused_for_space:
        print("Run the script again after freeing disk space to resume.")
    elif len(pending_songs) < len(all_pending_songs):
        print(
            f"Batch limit reached; {len(all_pending_songs) - len(pending_songs)} "
            "songs remain. Rerun to continue."
        )


if __name__ == "__main__":
    main()
