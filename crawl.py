import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


TRACK_ROW_SELECTOR = (
    '[data-testid="playlist-tracklist"] [data-testid="tracklist-row"]'
)
SCROLL_LIST_SCRIPT = """
element => {
    let node = element;
    while (
        node &&
        !["auto", "scroll"].includes(getComputedStyle(node).overflowY)
    ) {
        node = node.parentElement;
    }

    if (!node) {
        return null;
    }

    const max = node.scrollHeight - node.clientHeight;
    const next = Math.min(
        node.scrollTop + Math.max(node.clientHeight * 0.8, 300),
        max
    );
    node.scrollTop = next;
    return { top: node.scrollTop, max };
}
"""
EXTRACT_ROWS_SCRIPT = """
elements => elements.map(element => {
    const row = element.parentElement;
    const trackLink = element.querySelector('a[href*="/track/"]');
    const artistLinks = [...element.querySelectorAll('a[href*="/artist/"]')];
    const albumLinks = [...element.querySelectorAll('a[href*="/album/"]')];

    return {
        rowIndex: row ? row.getAttribute("aria-rowindex") : null,
        trackHref: trackLink ? trackLink.getAttribute("href") : null,
        trackName: trackLink ? trackLink.innerText.trim() : "",
        artists: artistLinks.map(link => link.innerText.trim()),
        albumName: albumLinks.length ? albumLinks[0].innerText.trim() : "",
        rowText: element.innerText.trim()
    };
})
"""


def _meta_content(soup, property_name):
    tag = soup.find("meta", attrs={"property": property_name})
    return tag.get("content", "") if tag else ""


def _parse_playlist_metadata(html, playlist_url):
    soup = BeautifulSoup(html, "html.parser")
    description = _meta_content(soup, "og:description")
    description_parts = [part.strip() for part in description.split("·")]
    total_match = re.search(r"(\d[\d,]*)\s+items?\b", description)
    tracklist = soup.find(attrs={"data-testid": "playlist-tracklist"})
    row_count = tracklist.get("aria-rowcount") if tracklist else None
    creator = soup.find("meta", attrs={"name": "music:creator"})
    image = _meta_content(soup, "og:image")
    playlist_id = urlparse(playlist_url).path.rstrip("/").split("/")[-1]

    if row_count and row_count.isdigit():
        total_items = max(int(row_count) - 1, 0)
    else:
        total_items = (
            int(total_match.group(1).replace(",", ""))
            if total_match
            else None
        )

    return {
        "playlist_id": playlist_id,
        "playlist_name": _meta_content(soup, "og:title"),
        "owner_name": (
            description_parts[1] if len(description_parts) >= 3 else ""
        ),
        "owner_url": creator.get("content", "") if creator else "",
        "total_items": total_items,
        "playlist_url": playlist_url,
        "image_url": image,
        "page_description": description,
    }


def _read_rendered_rows(page, playlist_url, total_items):
    tracks_by_position = {}

    for _ in range(300):
        rows = page.locator(TRACK_ROW_SELECTOR)
        rendered_rows = rows.evaluate_all(EXTRACT_ROWS_SCRIPT)

        for row in rendered_rows:
            row_index = row["rowIndex"]
            if not row_index or not row_index.isdigit():
                continue

            position = int(row_index) - 1
            if position < 1:
                continue
            if total_items is not None and position > total_items:
                continue
            if position in tracks_by_position or not row["trackHref"]:
                continue

            track_url = urljoin(playlist_url, row["trackHref"])
            track_id = urlparse(track_url).path.rstrip("/").split("/")[-1]
            duration_matches = re.findall(
                r"\b\d{1,2}:\d{2}\b",
                row["rowText"],
            )

            tracks_by_position[position] = {
                "playlist_position": position,
                "track_id": track_id,
                "track_name": row["trackName"],
                "artist_names": ", ".join(
                    artist for artist in row["artists"] if artist
                ),
                "album_name": row["albumName"],
                "duration": duration_matches[-1] if duration_matches else "",
                "track_url": track_url,
                "row_text": row["rowText"].replace("\n", " | "),
            }

        if total_items is not None and len(tracks_by_position) >= total_items:
            break
        if not rows.count():
            break

        scroll_state = rows.last.evaluate(SCROLL_LIST_SCRIPT)
        if not scroll_state or scroll_state["top"] >= scroll_state["max"]:
            page.wait_for_timeout(500)
            rows = page.locator(TRACK_ROW_SELECTOR)
            rendered_rows = rows.evaluate_all(EXTRACT_ROWS_SCRIPT)
            for row in rendered_rows:
                row_index = row["rowIndex"]
                if not row_index or not row_index.isdigit():
                    continue
                position = int(row_index) - 1
                if position < 1 or position in tracks_by_position:
                    continue
                if total_items is not None and position > total_items:
                    continue
                if not row["trackHref"]:
                    continue

                track_url = urljoin(playlist_url, row["trackHref"])
                track_id = urlparse(track_url).path.rstrip("/").split("/")[-1]
                duration_matches = re.findall(
                    r"\b\d{1,2}:\d{2}\b",
                    row["rowText"],
                )
                tracks_by_position[position] = {
                    "playlist_position": position,
                    "track_id": track_id,
                    "track_name": row["trackName"],
                    "artist_names": ", ".join(
                        artist for artist in row["artists"] if artist
                    ),
                    "album_name": row["albumName"],
                    "duration": (
                        duration_matches[-1] if duration_matches else ""
                    ),
                    "track_url": track_url,
                    "row_text": row["rowText"].replace("\n", " | "),
                }
            break

        page.wait_for_timeout(200)

    return [
        tracks_by_position[position]
        for position in sorted(tracks_by_position)
    ]


def scrape_playlists(playlist_urls):
    playlist_metadata = []
    playlist_tracks = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 900},
            locale="vi-VN",
        )

        try:
            for playlist_url in playlist_urls:
                response = page.goto(
                    playlist_url,
                    wait_until="domcontentloaded",
                    timeout=45000,
                )
                if response and response.status >= 400:
                    raise RuntimeError(
                        f"Spotify page returned HTTP {response.status}: "
                        f"{playlist_url}"
                    )

                try:
                    page.locator(TRACK_ROW_SELECTOR).first.wait_for(
                        timeout=20000
                    )
                except PlaywrightTimeoutError as exc:
                    raise RuntimeError(
                        f"Không thấy track row trên playlist: {playlist_url}"
                    ) from exc

                page.wait_for_timeout(1500)
                metadata = _parse_playlist_metadata(
                    page.content(),
                    playlist_url,
                )
                tracks = _read_rendered_rows(
                    page,
                    playlist_url,
                    metadata["total_items"],
                )

                metadata["scraped_track_count"] = len(tracks)
                metadata["scrape_complete"] = (
                    len(tracks) == metadata["total_items"]
                    if metadata["total_items"] is not None
                    else None
                )
                playlist_metadata.append(metadata)
                playlist_tracks.extend(
                    {**metadata, **track} for track in tracks
                )
                print(
                    f"Playlist {metadata['playlist_id']}: "
                    f"{len(tracks)}/{metadata['total_items']} tracks"
                )
        finally:
            browser.close()

    return playlist_metadata, playlist_tracks
