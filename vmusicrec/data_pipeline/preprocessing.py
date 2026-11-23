"""
vmusicrec.data_pipeline.preprocessing
======================================

Catalog and interaction preprocessing utilities for the V-MusicRec pipeline.

Classes
-------
CatalogPreprocessor
    Load, validate, and transform raw catalog / interaction files into clean
    DataFrames and sparse matrices ready for model training.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

__all__ = ["CatalogPreprocessor"]


def _text_column(raw: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    """Return the first non-empty text value from a list of possible columns."""
    result = pd.Series("", index=raw.index, dtype="string")
    for column in candidates:
        if column not in raw.columns:
            continue
        values = raw[column].astype("string").fillna("").str.strip()
        result = result.mask(result.eq(""), values)
    return result.fillna("")


def _truthy(values: pd.Series) -> pd.Series:
    """Check if series elements represent boolean truth values."""
    return values.astype("string").fillna("").str.strip().str.casefold().isin(
        {"true", "1", "yes", "y"}
    )


# ---------------------------------------------------------------------------
# Required columns that every loaded catalog must expose.
# ---------------------------------------------------------------------------
_CATALOG_REQUIRED = {"title", "artist"}
_INTERACTION_REQUIRED = {"user_id", "play_count"}

# Columns returned by load(); missing ones are filled with NaN / defaults.
_OUTPUT_COLUMNS = [
    "song_id",
    "track_id",
    "title",
    "artist",
    "genre",
    "genre_confidence",
    "lyrics",
    "lyrics_use_for_vector",
    "has_lyrics",
    "view_count",
    "like_count",
    "duration",
]


class CatalogPreprocessor:
    """Load, validate, and transform raw catalog / interaction CSV / Parquet files.

    The preprocessor is stateless; every method can be called independently.
    All public methods return a *new* DataFrame and never mutate inputs.

    Parameters
    ----------
    None — all configuration is supplied per-call.
    """

    # ------------------------------------------------------------------
    # Public API — catalog loading
    # ------------------------------------------------------------------

    @staticmethod
    def load(
        catalog_path: str | Path,
        lyrics_path: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        """Load and merge a song catalog into a clean, validated DataFrame.

        Supports both CSV (UTF-8 / UTF-8-BOM) and Parquet files.  When a
        separate *lyrics_path* is provided, it is loaded and left-joined onto
        the catalog on ``track_id``.

        Parameters
        ----------
        catalog_path:
            Path to the main catalog file (.csv or .parquet).
        lyrics_path:
            Optional path to a secondary file that contributes ``lyrics`` and
            ``lyrics_use_for_vector`` columns (CSV or Parquet).

        Returns
        -------
        pd.DataFrame
            Cleaned catalog with columns defined in ``_OUTPUT_COLUMNS``.
            A sequential integer ``song_id`` (0-based) is assigned after
            de-duplication.

        Raises
        ------
        FileNotFoundError
            If *catalog_path* or *lyrics_path* does not exist.
        ValueError
            If required columns are absent or ``track_id`` values are not unique.
        """
        catalog_path = Path(catalog_path)
        if not catalog_path.is_file():
            raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

        raw = CatalogPreprocessor._read_file(catalog_path)

        # Normalise column names to lowercase / underscore.
        raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]

        # Resolve track_id from either 'id' or 'track_id'.
        if "track_id" not in raw.columns and "id" in raw.columns:
            raw = raw.rename(columns={"id": "track_id"})
        if "track_id" not in raw.columns:
            raise ValueError("Catalog must contain a 'track_id' or 'id' column.")

        # Validate required columns.
        missing = _CATALOG_REQUIRED - set(raw.columns)
        if missing:
            raise ValueError(
                f"Catalog is missing required columns: {', '.join(sorted(missing))}"
            )

        # Merge optional lyrics file.
        if lyrics_path is not None:
            lyrics_path = Path(lyrics_path)
            if not lyrics_path.is_file():
                raise FileNotFoundError(f"Lyrics file not found: {lyrics_path}")
            lyrics_df = CatalogPreprocessor._read_file(lyrics_path)
            lyrics_df.columns = [
                str(c).strip().lower().replace(" ", "_") for c in lyrics_df.columns
            ]
            if "track_id" not in lyrics_df.columns and "id" in lyrics_df.columns:
                lyrics_df = lyrics_df.rename(columns={"id": "track_id"})
            # Keep only relevant columns from the lyrics file.
            keep_cols = ["track_id"] + [
                c for c in ("lyrics", "lyrics_use_for_vector", "lyrics_clean")
                if c in lyrics_df.columns and c not in raw.columns
            ]
            lyrics_df = lyrics_df[keep_cols].drop_duplicates(subset="track_id")
            raw = raw.merge(lyrics_df, on="track_id", how="left")

        # ------------------------------------------------------------------
        # Build a canonical output frame.
        # ------------------------------------------------------------------
        source_ids = _text_column(raw, ("id", "track_id"))
        titles = _text_column(raw, ("title_clean", "title"))
        artists = _text_column(raw, ("artist_clean", "artist"))
        lyrics = _text_column(raw, ("lyrics_clean", "lyrics"))
        if "lyrics_use_for_vector" in raw.columns:
            lyrics = lyrics.where(_truthy(raw["lyrics_use_for_vector"]), "")

        songs = pd.DataFrame(
            {
                "track_id": source_ids,
                "title": titles,
                "artist": artists,
                "lyrics": lyrics,
            }
        )

        copy_columns = (
            "dataset_source",
            "genre",
            "genre_confidence",
            "genre_source",
            "lyrics_quality",
            "lyrics_source",
            "lyrics_status",
            "match_score",
            "subtitle_clean",
            "duration",
            "duration_seconds",
            "view_count",
            "like_count",
            "upload_date",
            "lyrics_use_for_vector",
            "lyrics_clean_is_duplicate",
        )
        for col in copy_columns:
            if col in raw.columns:
                songs[col] = raw[col]

        # duration — accept either 'duration' or 'duration_seconds'.
        if "duration" not in songs.columns and "duration_seconds" in songs.columns:
            songs["duration"] = pd.to_numeric(songs["duration_seconds"], errors="coerce")
        elif "duration" in songs.columns and "duration_seconds" in songs.columns:
            songs["duration"] = pd.to_numeric(songs["duration"], errors="coerce").fillna(
                pd.to_numeric(songs["duration_seconds"], errors="coerce")
            )
        elif "duration" in songs.columns:
            songs["duration"] = pd.to_numeric(songs["duration"], errors="coerce")
        else:
            songs["duration"] = np.nan

        for col in ("view_count", "like_count"):
            if col in songs.columns:
                songs[col] = pd.to_numeric(songs[col], errors="coerce")
            else:
                songs[col] = np.nan

        songs["track_id"] = songs["track_id"].fillna("").astype(str).str.strip()
        songs["title"] = songs["title"].fillna("").astype(str).str.strip()
        songs["artist"] = songs["artist"].fillna("").astype(str).str.strip()
        songs["lyrics"] = songs["lyrics"].fillna("").astype(str).str.strip()
        if "genre" in songs.columns:
            songs["genre"] = songs["genre"].fillna("").astype(str).str.strip()
        else:
            songs["genre"] = ""
        if "genre_confidence" in songs.columns:
            songs["genre_confidence"] = songs["genre_confidence"].fillna("").astype(str).str.strip()
        else:
            songs["genre_confidence"] = ""

        # ------------------------------------------------------------------
        # Filtering and validation.
        # ------------------------------------------------------------------
        valid = songs["track_id"].ne("") & songs["title"].ne("")
        n_invalid = int((~valid).sum())
        if n_invalid:
            warnings.warn(
                f"Skipping {n_invalid} row(s) with empty track_id or title.",
                UserWarning,
                stacklevel=2,
            )
        songs = songs.loc[valid].reset_index(drop=True)

        if songs.empty:
            raise ValueError("Catalog contains no valid rows after filtering.")

        if songs["track_id"].duplicated().any():
            dupes = songs.loc[songs["track_id"].duplicated(keep=False), "track_id"].unique()
            raise ValueError(
                f"track_id must be unique; duplicated values: {list(dupes[:10])!r}"
            )

        # Assign sequential song_id.
        songs.insert(0, "song_id", np.arange(len(songs), dtype=np.int64))

        # has_lyrics flag.
        songs["has_lyrics"] = songs["lyrics"].ne("").astype(bool)

        # Ensure all expected output columns exist in the right order.
        for col in _OUTPUT_COLUMNS:
            if col not in songs.columns:
                songs[col] = np.nan if col in ("view_count", "like_count", "duration") else ""

        return songs[_OUTPUT_COLUMNS].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Public API — interaction loading
    # ------------------------------------------------------------------

    @staticmethod
    def load_interactions(
        csv_path: str | Path,
        songs: pd.DataFrame,
    ) -> pd.DataFrame:
        """Load user–song interactions, map ``track_id`` → ``song_id``, and aggregate.

        Accepts files with either a ``track_id`` column (mapped via *songs*) or
        a numeric ``song_id`` column.  Duplicate ``(user_id, song_id)`` rows are
        aggregated (sum of ``play_count``, mean of ``rating``).

        Parameters
        ----------
        csv_path:
            Path to the interaction CSV file.
        songs:
            Catalog DataFrame with at least ``track_id`` and ``song_id`` columns
            (as returned by :meth:`load`).

        Returns
        -------
        pd.DataFrame
            Columns: ``user_id`` (str), ``song_id`` (int), ``play_count`` (float),
            and optionally ``rating`` (float).

        Raises
        ------
        FileNotFoundError
            If *csv_path* does not exist.
        ValueError
            On schema errors, unknown track IDs, or invalid play_count values.
        """
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Interaction file not found: {csv_path}")

        raw = CatalogPreprocessor._read_file(csv_path)
        raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]

        # Column name aliases.
        aliases: dict[str, tuple[str, ...]] = {
            "user_id": ("user", "userid"),
            "play_count": ("playcount", "plays"),
        }
        for canonical, alts in aliases.items():
            if canonical not in raw.columns:
                match = next((a for a in alts if a in raw.columns), None)
                if match is not None:
                    raw = raw.rename(columns={match: canonical})

        if "user_id" not in raw.columns:
            raise ValueError("Interaction file must contain a 'user_id' column.")
        if "play_count" not in raw.columns:
            raw["play_count"] = 1.0

        track_to_song: dict[str, int] = dict(
            zip(songs["track_id"].astype(str), songs["song_id"])
        )

        # Detect track_id or song_id column
        target_col = None
        for col_candidate in ("track_id", "trackid", "song_id", "songid", "song"):
            if col_candidate in raw.columns:
                target_col = col_candidate
                break
        if target_col is None:
            raise ValueError("Interaction file must contain a 'track_id' or 'song_id' column.")

        # Check if column values match string track_ids (e.g. YouTube IDs like '-h6opKXNGBc')
        sample_vals = raw[target_col].dropna().astype(str).str.strip().head(50).tolist()
        is_track_id = any(val in track_to_song for val in sample_vals) or any(
            not (val.isdigit() or (val.startswith("-") and val[1:].isdigit()))
            for val in sample_vals
        )

        if is_track_id:
            raw["track_id"] = raw[target_col].astype("string").str.strip()
            raw = raw[raw["track_id"].isin(track_to_song)].copy()
            raw["song_id"] = raw["track_id"].map(track_to_song).astype(np.int64)
        else:
            raw["song_id"] = pd.to_numeric(raw[target_col], errors="raise").astype(np.int64)
            raw = raw[raw["song_id"].isin(set(songs["song_id"]))].copy()

        # Basic validation.
        if raw["user_id"].isna().any():
            raise ValueError("user_id cannot contain missing values.")
        raw["user_id"] = raw["user_id"].astype(str).str.strip()
        if raw["user_id"].eq("").any():
            raise ValueError("user_id cannot be an empty string.")

        raw["play_count"] = pd.to_numeric(raw["play_count"], errors="raise").astype(np.float64)
        if not np.isfinite(raw["play_count"]).all() or (raw["play_count"] <= 0).any():
            raise ValueError("play_count must be finite and greater than zero.")

        aggregations: dict[str, str] = {"play_count": "sum"}
        if "rating" in raw.columns:
            raw["rating"] = pd.to_numeric(raw["rating"], errors="raise").astype(np.float64)
            if (
                not np.isfinite(raw["rating"]).all()
                or (raw["rating"] < 1).any()
                or (raw["rating"] > 5).any()
            ):
                raise ValueError("rating must be finite and within [1, 5].")
            aggregations["rating"] = "mean"

        result = (
            raw.groupby(["user_id", "song_id"], as_index=False)
            .agg(aggregations)
            .sort_values(["user_id", "song_id"], kind="stable")
            .reset_index(drop=True)
        )
        result["song_id"] = result["song_id"].astype(np.int64)
        result["play_count"] = result["play_count"].astype(np.float64)
        return result

    # ------------------------------------------------------------------
    # Public API — train/test split
    # ------------------------------------------------------------------

    @staticmethod
    def train_test_split(
        interactions: pd.DataFrame,
        test_ratio: float = 0.2,
        min_interactions: int = 5,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Stratified per-user leave-out-last train/test split.

        Users with fewer than *min_interactions* total interactions are placed
        entirely in the training set.  When a ``timestamp`` column is present
        the split is chronological (the most recent *test_ratio* fraction of
        interactions goes to test); otherwise the held-out items are chosen
        at random.

        Parameters
        ----------
        interactions:
            DataFrame with columns ``user_id``, ``song_id``, and optionally
            ``timestamp``.
        test_ratio:
            Fraction of each eligible user's interactions to hold out.
        min_interactions:
            Minimum number of interactions a user must have to be included in
            the test set.  Users below this threshold remain training-only.
        random_state:
            Seed for reproducible random splits.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            ``(train, test)`` DataFrames with the same schema as *interactions*.
        """
        if not 0.0 < test_ratio < 1.0:
            raise ValueError("test_ratio must be strictly between 0 and 1.")
        if min_interactions < 2:
            raise ValueError("min_interactions must be at least 2.")

        required = {"user_id", "song_id"}
        missing = required - set(interactions.columns)
        if missing:
            raise ValueError(
                f"interactions is missing columns: {', '.join(sorted(missing))}"
            )

        rng = np.random.default_rng(random_state)
        has_timestamp = "timestamp" in interactions.columns

        train_indices: list[np.ndarray] = []
        test_indices: list[np.ndarray] = []

        for _, group in interactions.groupby("user_id", sort=False):
            idx = group.index.to_numpy()
            n = len(idx)
            if n < min_interactions:
                train_indices.append(idx)
                continue

            n_test = max(1, int(np.floor(n * test_ratio)))

            if has_timestamp:
                order = np.argsort(
                    group["timestamp"].to_numpy(dtype=np.float64), kind="stable"
                )
                sorted_idx = idx[order]
                test_indices.append(sorted_idx[-n_test:])
                train_indices.append(sorted_idx[:-n_test])
            else:
                shuffled = rng.permutation(idx)
                test_indices.append(shuffled[:n_test])
                train_indices.append(shuffled[n_test:])

        train_flat = np.concatenate(train_indices) if train_indices else np.array([], dtype=np.int64)
        test_flat = np.concatenate(test_indices) if test_indices else np.array([], dtype=np.int64)

        train = interactions.loc[train_flat].sort_values(["user_id", "song_id"], kind="stable").reset_index(drop=True)
        test = interactions.loc[test_flat].sort_values(["user_id", "song_id"], kind="stable").reset_index(drop=True)
        return train, test

    # ------------------------------------------------------------------
    # Public API — sparse matrix construction
    # ------------------------------------------------------------------

    @staticmethod
    def interactions_to_sparse_matrix(
        interactions: pd.DataFrame,
        n_users: int,
        n_items: int,
        value_col: str = "play_count",
    ) -> csr_matrix:
        """Convert an interaction DataFrame to a CSR sparse matrix.

        Parameters
        ----------
        interactions:
            DataFrame with integer-indexed ``user_id`` (must already be mapped
            to 0-based indices) and ``song_id`` columns.
        n_users:
            Total number of users (number of rows in the output matrix).
        n_items:
            Total number of items (number of columns in the output matrix).
        value_col:
            Column to use as the matrix values (default: ``'play_count'``).

        Returns
        -------
        csr_matrix
            Shape ``(n_users, n_items)``, dtype ``float64``.

        Notes
        -----
        *user_id* must be integer-valued (0-based) in *interactions*.  Use
        :meth:`build_user_item_mappings` to obtain the mapping before calling
        this method.
        """
        if value_col not in interactions.columns:
            raise ValueError(f"Column '{value_col}' not found in interactions.")

        rows = interactions["user_id"].to_numpy(dtype=np.int64)
        cols = interactions["song_id"].to_numpy(dtype=np.int64)
        data = interactions[value_col].to_numpy(dtype=np.float64)

        if rows.min() < 0 or rows.max() >= n_users:
            raise ValueError("user_id indices are out of range [0, n_users).")
        if cols.min() < 0 or cols.max() >= n_items:
            raise ValueError("song_id indices are out of range [0, n_items).")

        matrix = csr_matrix((data, (rows, cols)), shape=(n_users, n_items), dtype=np.float64)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        return matrix

    # ------------------------------------------------------------------
    # Public API — user/item index mappings
    # ------------------------------------------------------------------

    @staticmethod
    def build_user_item_mappings(
        interactions: pd.DataFrame,
    ) -> tuple[dict, dict, dict, dict]:
        """Build bidirectional user ↔ index and song ↔ index mappings.

        Parameters
        ----------
        interactions:
            DataFrame with ``user_id`` (str) and ``song_id`` (int) columns.

        Returns
        -------
        tuple[dict, dict, dict, dict]
            ``(user_to_idx, idx_to_user, song_to_idx, idx_to_song)``

            * ``user_to_idx``: ``{user_id_str: int}``
            * ``idx_to_user``: ``{int: user_id_str}``
            * ``song_to_idx``: ``{song_id_int: int}``
            * ``idx_to_song``: ``{int: song_id_int}``
        """
        unique_users: list[str] = sorted(interactions["user_id"].astype(str).unique())
        unique_songs: list[int] = sorted(interactions["song_id"].astype(int).unique())

        user_to_idx: dict[str, int] = {u: i for i, u in enumerate(unique_users)}
        idx_to_user: dict[int, str] = {i: u for u, i in user_to_idx.items()}
        song_to_idx: dict[int, int] = {s: i for i, s in enumerate(unique_songs)}
        idx_to_song: dict[int, int] = {i: s for s, i in song_to_idx.items()}

        return user_to_idx, idx_to_user, song_to_idx, idx_to_song

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_file(path: Path) -> pd.DataFrame:
        """Read CSV or Parquet based on file extension."""
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return pd.read_parquet(path)
        # Default: treat as CSV (handles .csv, .tsv, .txt).
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
