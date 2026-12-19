"""Fetch lyrics for unique tracks in the existing Spotify tracks CSV."""

import argparse
import csv
import difflib
import re
import time
import unicodedata
from pathlib import Path

from zingmp3_api import ZingMp3


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    ROOT_DIR
    / "musicrecommend"
    / "data"
    / "spotify_test_2_playlist_tracks.csv"
)
DEFAULT_OUTPUT = ROOT_DIR / "dataMP" / "zingmp3_lyrics.csv"
ERROR_STATUSES = {"search_error", "lyric_error"}
MIN_TITLE_SIMILARITY = 0.72
MIN_MATCH_SCORE = 0.78
OUTPUT_FIELDS = (
    "source_key",
    "spotify_track_id",
    "spotify_track_name",
    "spotify_artist_names",
    "search_query",
    "status",
    "zing_song_id",
    "zing_title",
    "zing_artists",
    "zing_album",
    "zing_song_url",
    "match_score",
    "has_lyric",
    "lyrics_text",
    "lyric_line_count",
    "lyric_word_count",
    "lyric_char_count",
    "error",
)


def _normalize(value):
    value = str(value or "")
    value = re.sub(
        r"\b(?:feat(?:uring)?|ft)\.?\s+.*$",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    value = value.replace("Đ", "D").replace("đ", "d")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _artist_similarity(source_artists, zing_artists):
    source_tokens = set(_normalize(source_artists).split())
    zing_tokens = set(_normalize(zing_artists).split())
    if not source_tokens or not zing_tokens:
        return 0.0
    return len(source_tokens & zing_tokens) / len(source_tokens | zing_tokens)


def _select_match(source, songs):
    source_title = _normalize(source.get("track_name", ""))
    if not source_title:
        return None, 0.0

    best_song = None
    best_score = 0.0
    best_title_score = 0.0
    for song in songs:
        if not isinstance(song, dict):
            raise RuntimeError("Zing MP3 search returned a malformed song item.")
        if not song.get("encodeId"):
            continue

        zing_title = _normalize(song.get("title", ""))
        if not zing_title:
            continue
        title_score = difflib.SequenceMatcher(
            None,
            source_title,
            zing_title,
            autojunk=False,
        ).ratio()
        artist_score = _artist_similarity(
            source.get("artist_names", ""),
            song.get("artistsNames", ""),
        )
        score = 0.75 * title_score + 0.25 * artist_score
        if score > best_score:
            best_song = song
            best_score = score
            best_title_score = title_score

    if (
        best_title_score < MIN_TITLE_SIMILARITY
        or best_score < MIN_MATCH_SCORE
    ):
        return None, best_score
    return best_song, best_score


def _call_api(call, delay, retries):
    result = None
    for attempt in range(retries):
        if attempt:
            time.sleep(delay * attempt)
        ZingMp3.CTIME = str(int(time.time()))
        result = call()
        if not isinstance(result, dict):
            raise RuntimeError("Zing MP3 returned an unexpected response.")
        if result.get("err") == 0:
            return result
        if result.get("err") == -104:
            continue
    return result


def _track_key(track_id, query):
    if track_id:
        return f"spotify:{track_id}"
    return f"query:{_normalize(query)}"


def _make_record(source, query, status):
    track_id = (source.get("track_id") or "").strip()
    return {
        "source_key": _track_key(track_id, query),
        "spotify_track_id": track_id,
        "spotify_track_name": source.get("track_name", ""),
        "spotify_artist_names": source.get("artist_names", ""),
        "search_query": query,
        "status": status,
        "zing_song_id": "",
        "zing_title": "",
        "zing_artists": "",
        "zing_album": "",
        "zing_song_url": "",
        "match_score": None,
        "has_lyric": None,
        "lyrics_text": "",
        "lyric_line_count": 0,
        "lyric_word_count": 0,
        "lyric_char_count": 0,
        "error": "",
    }


def _flatten_lyrics(sentences):
    lines = []
    word_count = 0
    closing_punctuation = ",.;:!?%)]}»”’…"
    opening_punctuation = "([{«“‘"

    for sentence in sentences:
        words = []
        for word in sentence["words"]:
            text = word["data"].strip()
            if not text:
                continue
            word_count += 1
            if (
                words
                and text[0] not in closing_punctuation
                and words[-1][-1] not in opening_punctuation
            ):
                words.append(" ")
            words.append(text)

        line = "".join(words).strip()
        if line:
            lines.append(line)

    return "\n".join(lines), len(lines), word_count


def _attach_song(record, song, score):
    album = song.get("album")
    record.update(
        {
            "zing_song_id": song.get("encodeId", ""),
            "zing_title": song.get("title", ""),
            "zing_artists": song.get("artistsNames", ""),
            "zing_album": (
                album.get("name", "") if isinstance(album, dict) else ""
            ),
            "zing_song_url": song.get("link", ""),
            "match_score": round(score, 4),
            "has_lyric": song.get("hasLyric"),
        }
    )


def _load_completed(output_path):
    completed = set()
    if not output_path.is_file():
        return completed

    with output_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        reader = csv.DictReader(output_file)
        if reader.fieldnames is None:
            return completed
        if not {"source_key", "status"}.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV output is missing resume columns: {output_path}"
            )
        for record in reader:
            source_key = record.get("source_key")
            if source_key and record.get("status") not in ERROR_STATUSES:
                completed.add(source_key)
    return completed


def _process_track(source, query, delay, retries):
    record = _make_record(source, query, "search_error")
    search = _call_api(
        lambda: ZingMp3.search(query),
        delay,
        retries,
    )
    if search.get("err") != 0:
        record["error"] = (
            f"Zing search error {search.get('err')}: "
            f"{search.get('msg', '')}"
        )
        return record

    data = search.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Zing MP3 search response has no data object.")
    songs = data.get("songs") or []
    if not isinstance(songs, list):
        raise RuntimeError("Zing MP3 search response has an invalid songs list.")

    best_song, match_score = _select_match(source, songs)
    if best_song is None:
        record["status"] = "no_match"
        return record
    _attach_song(record, best_song, match_score)

    if best_song.get("hasLyric") is False:
        record["status"] = "lyrics_unavailable"
        return record

    lyric_result = _call_api(
        lambda: ZingMp3.get_lyric(best_song["encodeId"]),
        delay,
        retries,
    )
    if lyric_result.get("err") != 0:
        record["status"] = "lyric_error"
        record["error"] = (
            f"Zing lyric error {lyric_result.get('err')}: "
            f"{lyric_result.get('msg', '')}"
        )
        return record

    lyric_data = lyric_result.get("data")
    if not isinstance(lyric_data, dict):
        raise RuntimeError("Zing MP3 lyric response has no data object.")
    sentences = lyric_data.get("sentences") or []
    if not isinstance(sentences, list):
        raise RuntimeError("Zing MP3 lyric response has invalid sentences.")
    for sentence in sentences:
        if not isinstance(sentence, dict):
            raise RuntimeError("Zing MP3 returned a malformed lyric sentence.")
        words = sentence.get("words")
        if not isinstance(words, list):
            raise RuntimeError("Zing MP3 returned a lyric sentence without words.")
        for word in words:
            if not isinstance(word, dict) or not isinstance(
                word.get("data"), str
            ):
                raise RuntimeError("Zing MP3 returned a malformed lyric word.")

    lyrics_text, line_count, word_count = _flatten_lyrics(sentences)
    record["lyrics_text"] = lyrics_text
    record["lyric_line_count"] = line_count
    record["lyric_word_count"] = word_count
    record["lyric_char_count"] = len(lyrics_text)
    has_text = bool(lyrics_text)
    record["status"] = "success" if has_text else "empty_lyric"
    return record


def crawl_tracks(input_path, output_path, limit=0, delay=0.5, retries=3):
    if not input_path.is_file():
        raise FileNotFoundError(f"Spotify track CSV not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")
    if output_path.suffix.lower() != ".csv":
        raise ValueError("Output must be a .csv file for Excel/pandas use.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed(output_path)
    input_track_keys = set()
    status_counts = {}
    processed = 0
    skipped = 0

    with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        required_fields = {"track_id", "track_name", "artist_names"}
        missing_fields = required_fields.difference(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                "Input CSV is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )

        has_existing_output = (
            output_path.is_file() and output_path.stat().st_size > 0
        )
        output_encoding = "utf-8" if has_existing_output else "utf-8-sig"
        output_mode = "a" if has_existing_output else "w"
        with output_path.open(
            output_mode,
            encoding=output_encoding,
            newline="",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=OUTPUT_FIELDS,
                extrasaction="raise",
            )
            if not has_existing_output:
                writer.writeheader()
                output_file.flush()

            for source in reader:
                track_id = (source.get("track_id") or "").strip()
                track_name = (source.get("track_name") or "").strip()
                artist_names = (source.get("artist_names") or "").strip()
                query = " ".join(
                    part for part in (track_name, artist_names) if part
                )
                if not query:
                    continue

                source_key = _track_key(track_id, query)
                if source_key in input_track_keys:
                    continue
                input_track_keys.add(source_key)
                if source_key in completed:
                    skipped += 1
                    continue
                if limit and processed >= limit:
                    break

                record = _process_track(source, query, delay, retries)
                writer.writerow(record)
                output_file.flush()
                processed += 1
                status_counts[record["status"]] = (
                    status_counts.get(record["status"], 0) + 1
                )

                if processed % 25 == 0:
                    print(
                        f"Processed {processed} tracks this run; "
                        f"latest status: {record['status']}."
                    )

    print(f"Processed this run: {processed}")
    print(f"Already completed and skipped: {skipped}")
    print(f"Statuses this run: {status_counts}")
    print(f"Saved lyrics and track status to: {output_path}")
    return status_counts


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Match Spotify tracks to Zing MP3 and save available lyrics "
            "and track features in an Excel-friendly CSV."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum new unique tracks to process; 0 means all (default: all).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds between API attempts (default: 0.5).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Maximum attempts for each API request (default: 3).",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or greater.")
    if args.delay < 0:
        parser.error("--delay must be zero or greater.")
    if args.retries < 1:
        parser.error("--retries must be at least one.")

    crawl_tracks(
        args.input,
        args.output,
        limit=args.limit,
        delay=args.delay,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
