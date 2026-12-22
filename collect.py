"""Collect audio features from available ZingMP3 streams, respecting access limits."""
import argparse
import csv
import json
import sqlite3
import subprocess
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

COLS = (["tempo"] + [f"chroma_{i:02d}" for i in range(1, 13)]
        + [f"mfcc_{i:02d}" for i in range(1, 14)]
        + ["spectral_centroid", "zero_crossing_rate"])

AGENT = "DS300-AudioFeatures/1.0"


def clean(value):
    return " ".join(unicodedata.normalize("NFC", str(value or "")).casefold().split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", type=Path, default=Path("queue.csv"))
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--hours", type=float, default=8)
    args = p.parse_args()
    if not 0 < args.hours <= 24:
        p.error("--hours must be in (0, 24]")
    import imageio_ffmpeg
    import librosa
    import numpy as np
    import requests
    from zingmp3_api import ZingMp3

    with args.queue.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["track_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate queue IDs")
    session = requests.Session()
    session.headers["User-Agent"] = AGENT
    ZingMp3.session.headers["User-Agent"] = AGENT
    rules = RobotFileParser()
    response = session.get("https://zingmp3.vn/robots.txt", timeout=20)
    response.raise_for_status()
    rules.parse(response.text.splitlines())
    if not rules.can_fetch(AGENT, "https://zingmp3.vn/api/v2/song/get/streaming"):
        raise PermissionError("ZingMP3 robots.txt disallows the API")
    delay = max(1.5, rules.crawl_delay(AGENT) or 0, rules.crawl_delay("*") or 0)
    last_status = [None]

    def observe(response, *a, **kw):
        last_status[0] = response.status_code

    ZingMp3.session.hooks["response"].append(observe)
    args.output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.output / "progress.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY,status TEXT,detail TEXT,features TEXT)")
    db.commit()
    start = time.monotonic()
    try:
        done = {r[0] for r in db.execute("SELECT id FROM results")}
        success = 0
        for row in rows:
            key = row["track_id"]
            if key in done:
                continue
            if time.monotonic() - start >= args.hours * 3600:
                break
            time.sleep(delay)
            if not rules.can_fetch(AGENT, row["page_url"]):
                status, detail, payload = "disallowed", "robots", None
            else:
                status, detail, payload = "error", "", None
                last_status[0] = None
                try:
                    # The library signs with _get_ctime but sends CTIME in the
                    # request. Keep both timestamps consistent for this call.
                    ZingMp3.CTIME = str(int(time.time()))
                    ZingMp3._get_ctime = lambda: ZingMp3.CTIME
                    song = ZingMp3.get_song(key)
                    if last_status[0] in (401, 403, 429):
                        raise PermissionError("API access limited")
                    err = song.get("err")
                    if err == -1150:
                        status = "unavailable"
                    elif err == -104:
                        raise PermissionError("API signature rejected; stop and inspect")
                    elif err != 0:
                        status, detail = "api_error", str(err)
                    else:
                        data = song.get("data") or {}
                        # The streaming endpoint may return only URLs. In that
                        # case identity relies on the exact assigned Zing ID.
                        if data.get("title") and clean(data["title"]) != clean(row["title"]):
                            status, detail = "mismatch", "title"
                        else:
                            url = data.get("128") or ""
                            body = bytearray()
                            for _ in range(5):
                                u = urlsplit(url)
                                host = u.hostname or ""
                                if u.scheme != "https" or not host.endswith((".zmdcdn.me", ".zadn.vn")):
                                    raise ValueError("No approved public stream")
                                with session.get(url, stream=True, timeout=(10, 25), allow_redirects=False) as stream:
                                    if stream.status_code in (401, 403, 429):
                                        raise PermissionError("Stream access limited")
                                    if stream.status_code in (301, 302, 303, 307, 308):
                                        url = urljoin(url, stream.headers.get("Location", ""))
                                        continue
                                    stream.raise_for_status()
                                    if not stream.headers.get("Content-Type", "").lower().startswith("audio/"):
                                        raise ValueError("Not an audio response")
                                    for chunk in stream.iter_content(65536):
                                        body.extend(chunk)
                                        if len(body) >= 1048576:
                                            break
                                    break
                            else:
                                raise ValueError("Too many redirects")
                            decoded = subprocess.run(
                                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", "pipe:0", "-t", "30",
                                 "-f", "f32le", "-ac", "1", "-ar", "22050", "pipe:1"],
                                input=bytes(body), capture_output=True, timeout=35)
                            y = np.frombuffer(decoded.stdout, dtype="<f4")
                            if len(y) < 5 * 22050 or not np.isfinite(y).all() or not np.any(y):
                                raise ValueError("Insufficient decoded audio")
                            s = np.abs(librosa.stft(y))
                            tempo, _ = librosa.beat.beat_track(y=y, sr=22050)
                            features = [float(np.asarray(tempo).reshape(-1)[0]),
                                        *librosa.feature.chroma_stft(S=s, sr=22050).mean(axis=1),
                                        *librosa.feature.mfcc(y=y, sr=22050, n_mfcc=13).mean(axis=1),
                                        librosa.feature.spectral_centroid(S=s, sr=22050).mean(),
                                        librosa.feature.zero_crossing_rate(y).mean()]
                            if len(features) != len(COLS) or not np.isfinite(features).all():
                                raise ValueError("Invalid features")
                            status, payload = "success", json.dumps(list(map(float, features)), allow_nan=False)
                            success += 1
                except PermissionError:
                    raise
                except Exception as exc:
                    status, detail = "error", type(exc).__name__
            with db:
                db.execute("INSERT INTO results VALUES(?,?,?,?)", (key, status, detail, payload))
            done.add(key)
            if len(done) % 20 == 0:
                print("checked", len(done), "new success", success, flush=True)
    finally:
        print(dict(db.execute("SELECT status,COUNT(*) FROM results GROUP BY status")), flush=True)
        db.close()


if __name__ == "__main__":
    main()
