import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from crawl import scrape_playlists


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ENV_FILE = BASE_DIR / ".env"
PLAYLISTS_FILE = DATA_DIR / "spotify_test_2_playlist_metadata.csv"
TRACKS_FILE = DATA_DIR / "spotify_test_2_playlist_tracks.csv"

SEARCH_QUERY = "V-Pop"
SEARCH_LIMIT = 10
MAX_PLAYLISTS_TO_TEST = 1000


def load_env_file(path):
    if not path.is_file():
        return

    with path.open(encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file(ENV_FILE)

CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")

if not CLIENT_ID or not CLIENT_SECRET:
    raise RuntimeError(
        "Thiếu SPOTIFY_CLIENT_ID hoặc SPOTIFY_CLIENT_SECRET. "
        f"Hãy khai báo trong {ENV_FILE}."
    )

spotify = spotipy.Spotify(
    auth_manager=SpotifyClientCredentials(
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
    )
)


def find_playlists():
    selected_ids = set()
    offset = 0

    while len(selected_ids) < MAX_PLAYLISTS_TO_TEST:
        results = spotify.search(
            q=SEARCH_QUERY,
            type="playlist",
            limit=SEARCH_LIMIT,
            offset=offset,
        )
        page = results["playlists"]
        items = page["items"]

        if not items:
            break

        for playlist in items:
            if not playlist:
                continue

            playlist_id = playlist["id"]
            if playlist_id in selected_ids:
                continue

            external_urls = playlist.get("external_urls") or {}
            owner = playlist.get("owner") or {}
            playlist_url = external_urls.get("spotify") or (
                f"https://open.spotify.com/playlist/{playlist_id}"
            )
            selected_ids.add(playlist_id)
            yield {
                "api_playlist_id": playlist_id,
                "api_playlist_name": playlist.get("name"),
                "api_owner_name": owner.get("display_name"),
                "api_description": playlist.get("description"),
                "api_is_public": playlist.get("public"),
                "api_search_query": SEARCH_QUERY,
                "api_playlist_url": playlist_url,
            }

            if len(selected_ids) == MAX_PLAYLISTS_TO_TEST:
                break

        offset += len(items)
        if not page.get("next"):
            break

    if not selected_ids:
        raise RuntimeError(
            f"Spotify API không trả playlist nào cho từ khóa '{SEARCH_QUERY}'."
        )


def write_csv(dataframe, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataframe.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        alternate_path = path.with_name(
            f"{path.stem}_{timestamp}{path.suffix}"
        )
        dataframe.to_csv(
            alternate_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(
            "Could not overwrite the CSV (it may be open). "
            f"Saved instead as {alternate_path.name}."
        )
        return alternate_path


def main():
    print(f"Searching Spotify API for up to {MAX_PLAYLISTS_TO_TEST} playlists...")
    playlist_metadata = []
    playlist_tracks = []
    playlist_count = 0

    for api_metadata in find_playlists():
        playlist_count += 1
        print(
            f"Found playlist {playlist_count}; crawling "
            f"{api_metadata['api_playlist_url']}..."
        )
        scraped_metadata, scraped_tracks = scrape_playlists(
            [api_metadata["api_playlist_url"]]
        )

        for metadata in scraped_metadata:
            metadata.update(api_metadata)

        for track in scraped_tracks:
            track.update(api_metadata)

        playlist_metadata.extend(scraped_metadata)
        playlist_tracks.extend(scraped_tracks)

        playlists_output = write_csv(
            pd.DataFrame(playlist_metadata),
            PLAYLISTS_FILE,
        )
        if playlist_tracks:
            tracks_output = write_csv(
                pd.DataFrame(playlist_tracks),
                TRACKS_FILE,
            )
        else:
            tracks_output = None

        print(f"Saved playlist metadata: {playlists_output}")
        if tracks_output:
            print(
                f"Saved {len(playlist_tracks)} track rows with metadata: "
                f"{tracks_output}"
            )

    if not playlist_tracks:
        raise RuntimeError(
            "Không lấy được track nào; metadata playlist đã được lưu, "
            "nhưng không có dữ liệu để ghi file track."
        )

    incomplete = [
        playlist
        for playlist in playlist_metadata
        if playlist["scrape_complete"] is False
    ]

    print(f"Processed {playlist_count} playlists.")
    print(f"Saved playlist metadata: {playlists_output}")
    print(
        f"Saved {len(playlist_tracks)} track rows with metadata: "
        f"{tracks_output}"
    )
    if incomplete:
        print(
            "Some playlist pages exposed fewer track rows than their "
            "reported item count: "
            + ", ".join(
                f"{item['playlist_id']} "
                f"({item['scraped_track_count']}/{item['total_items']})"
                for item in incomplete
            )
        )


if __name__ == "__main__":
    main()
