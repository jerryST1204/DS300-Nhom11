"""
vmusicrec.data_pipeline.feature_extractor
==========================================

Builds feature matrices used by the content and popularity engines.

Classes
-------
FeatureExtractor
    Builds TF-IDF content features, popularity score arrays, and loads
    pre-computed emotion embeddings from disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

__all__ = ["FeatureExtractor"]

import html
import re

_TIMESTAMP = re.compile(r"(?m)^\s*\d{2}:\d{2}:\d{2}[.,]\d{3}\s+-->\s+.*$")
_HEADER = re.compile(r"(?im)^\s*(?:WEBVTT|Kind:.*|Language:.*)$")
_TAG = re.compile(r"<[^>]*>")


def _clean_subtitle(value: object) -> str:
    """Strip VTT/SRT timestamps, HTML tags, and block numbers from text."""
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = _HEADER.sub(" ", text)
    text = _TIMESTAMP.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)
    text = re.sub(r"[♪♫]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tfidf_block(texts: pd.Series, n_rows: int) -> csr_matrix:
    """Fit and transform a TF-IDF vectorizer on *texts*, returning a CSR block.

    Uses char_wb analyser with n-gram range (2, 5), sublinear TF, and up to
    150,000 features — the same settings as ContentBasedRecommender.

    Parameters
    ----------
    texts:
        Series of strings (empty strings allowed; NaN is treated as empty).
    n_rows:
        Expected number of rows (used only for the zero-column fallback).

    Returns
    -------
    csr_matrix
        Shape ``(n_rows, n_features)``.
    """
    values = texts.fillna("").astype(str).str.strip()
    if not values.ne("").any():
        return csr_matrix((n_rows, 0), dtype=np.float64)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        lowercase=True,
        sublinear_tf=True,
        max_features=150_000,
        dtype=np.float64,
    )
    return vectorizer.fit_transform(values)


class FeatureExtractor:
    """Build item feature matrices for content-based and popularity engines.

    All methods are **static** — the class acts as a namespace.  Instantiate
    it if you want to store intermediate state (not currently needed).
    """

    # ------------------------------------------------------------------
    # TF-IDF content features
    # ------------------------------------------------------------------

    @staticmethod
    def build_tfidf_features(
        songs: pd.DataFrame,
        genre_weight: float = 1.0,
        text_weight: float = 1.0,
        lyrics_weight: float = 2.0,
    ) -> csr_matrix:
        """Build the L2-normalised item feature matrix used by ContentEngine.

        The feature matrix is built identically to
        :meth:`ContentBasedRecommender.fit` in the existing codebase:

        1. Genre one-hot with confidence weights (high→1, medium→0.75,
           low→0.25, very_low→0.1) scaled by *genre_weight*.
        2. TF-IDF on ``title + artist`` (char_wb, 2–5 grams, 150k features)
           scaled by *text_weight*.
        3. TF-IDF on cleaned lyrics (only rows where ``lyrics_use_for_vector``
           is truthy) scaled by *lyrics_weight*.

        All blocks are horizontally stacked and L2-normalised.

        Parameters
        ----------
        songs:
            Catalog DataFrame with at least ``song_id`` and ``title``.
            Optional enriching columns: ``artist``, ``genre``,
            ``genre_confidence``, ``lyrics`` / ``lyrics_clean``,
            ``lyrics_use_for_vector``.
        genre_weight, text_weight, lyrics_weight:
            Positive scaling factors for each feature block.

        Returns
        -------
        csr_matrix
            Shape ``(n_songs, n_features)``, L2-normalised rows.

        Raises
        ------
        ValueError
            If weights are non-positive / non-finite, or required columns are
            absent.
        """
        for name, val in (
            ("genre_weight", genre_weight),
            ("text_weight", text_weight),
            ("lyrics_weight", lyrics_weight),
        ):
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a finite positive number.")

        required = {"song_id", "title"}
        missing = required - set(songs.columns)
        if missing:
            raise ValueError(f"songs is missing columns: {', '.join(sorted(missing))}")
        if songs.empty:
            raise ValueError("songs must contain at least one row.")

        catalog = songs.reset_index(drop=True).copy()
        catalog["title"] = catalog["title"].astype(str).str.strip()
        if "artist" not in catalog.columns:
            catalog["artist"] = ""
        catalog["artist"] = catalog["artist"].fillna("").astype(str).str.strip()

        n_rows = len(catalog)
        feature_blocks: list[csr_matrix] = []

        # --- Genre block ---
        if "genre" in catalog.columns:
            genres = catalog["genre"].fillna("").astype(str).str.strip()
            valid = genres.ne("") & genres.ne("Other/Unknown")
            if valid.any():
                genre_codes, unique_genres = pd.factorize(genres[valid], sort=True)
                genre_rows = np.flatnonzero(valid.to_numpy())
                confidence = (
                    catalog.get(
                        "genre_confidence",
                        pd.Series("unknown", index=catalog.index),
                    )
                    .fillna("unknown")
                    .astype(str)
                    .str.casefold()
                )
                confidence_weights = confidence.map(
                    {"high": 1.0, "medium": 0.75, "low": 0.25, "very_low": 0.1}
                ).fillna(0.0)
                genre_features = csr_matrix(
                    (
                        confidence_weights.iloc[genre_rows].to_numpy(dtype=np.float64),
                        (genre_rows, genre_codes),
                    ),
                    shape=(n_rows, len(unique_genres)),
                )
                feature_blocks.append(genre_features * genre_weight)

        # --- Text (title + artist) block ---
        title_artist = catalog["title"] + " " + catalog["artist"]
        feature_blocks.append(_tfidf_block(title_artist, n_rows) * text_weight)

        # --- Lyrics block ---
        lyrics_col = "lyrics_clean" if "lyrics_clean" in catalog.columns else "lyrics"
        if lyrics_col in catalog.columns:
            lyrics = catalog[lyrics_col].fillna("").astype(str).str.strip()
            if "lyrics_use_for_vector" in catalog.columns:
                use_flag = (
                    catalog["lyrics_use_for_vector"]
                    .astype("string")
                    .fillna("")
                    .str.strip()
                    .str.casefold()
                    .isin({"true", "1", "yes", "y"})
                )
                lyrics = lyrics.where(use_flag, "")
            lyrics = lyrics.map(_clean_subtitle)
            feature_blocks.append(_tfidf_block(lyrics, n_rows) * lyrics_weight)

        combined = hstack(feature_blocks, format="csr")
        return normalize(combined, norm="l2")

    # ------------------------------------------------------------------
    # Popularity scores
    # ------------------------------------------------------------------

    @staticmethod
    def build_popularity_scores(catalog: pd.DataFrame) -> np.ndarray:
        """Compute percentile-rank popularity scores from view/like counts.

        Replicates the ``_metadata_popularity`` helper in ``model_bundle.py``.
        Each of ``view_count`` and ``like_count`` is percentile-ranked
        independently over valid (non-null, non-negative) rows, then the ranks
        are averaged per song.  Songs with no valid metadata receive ``-inf``.

        Parameters
        ----------
        catalog:
            DataFrame with optional ``view_count`` and ``like_count`` columns.

        Returns
        -------
        np.ndarray
            Shape ``(n_songs,)``, dtype ``float64``.  Values are in [0, 1]
            for songs with metadata, ``-inf`` otherwise.
        """
        component_scores: list[np.ndarray] = []
        for column in ("view_count", "like_count"):
            if column not in catalog.columns:
                continue
            values = pd.to_numeric(catalog[column], errors="coerce")
            valid = values.notna() & values.ge(0)
            if not valid.any():
                continue
            ranks = pd.Series(np.nan, index=catalog.index, dtype=np.float64)
            n_valid = int(valid.sum())
            if n_valid == 1:
                ranks.loc[valid] = 1.0
            else:
                ranks.loc[valid] = (values.loc[valid].rank(method="average") - 1) / (
                    n_valid - 1
                )
            component_scores.append(ranks.to_numpy(dtype=np.float64))

        if not component_scores:
            return np.full(len(catalog), -np.inf, dtype=np.float64)

        matrix = np.vstack(component_scores)
        finite_mask = np.isfinite(matrix)
        counts = finite_mask.sum(axis=0)
        scores = np.divide(
            np.nansum(matrix, axis=0),
            counts,
            out=np.full(len(catalog), -np.inf, dtype=np.float64),
            where=counts > 0,
        )
        return scores

    # ------------------------------------------------------------------
    # Emotion embeddings
    # ------------------------------------------------------------------

    @staticmethod
    def load_emotion_embeddings(
        artifact_dir: str | Path,
    ) -> tuple[np.ndarray, list[str]]:
        """Load pre-computed emotion embeddings from an artifact directory.

        Looks for the full embedding file first (``vietnam_song_emotion_embeddings.npy``
        and ``song_ids.json``); falls back to the sample variants when the
        full files are absent.

        Parameters
        ----------
        artifact_dir:
            Directory produced by ``emotion_pipeline.py``.

        Returns
        -------
        tuple[np.ndarray, list[str]]
            ``(matrix, track_id_list)`` where *matrix* has shape
            ``(n_songs, embedding_dim)`` and *track_id_list* lists the
            corresponding track IDs in the same order.

        Raises
        ------
        FileNotFoundError
            If neither the full nor the sample files are found.
        ValueError
            If the JSON file is malformed or sizes do not match.
        """
        artifact_dir = Path(artifact_dir)
        matrix_path = artifact_dir / "vietnam_song_emotion_embeddings.npy"
        ids_path = artifact_dir / "song_ids.json"

        if not matrix_path.is_file() or not ids_path.is_file():
            matrix_path = artifact_dir / "vietnam_song_emotion_embeddings.sample.npy"
            ids_path = artifact_dir / "song_ids.sample.json"

        if not matrix_path.is_file() or not ids_path.is_file():
            raise FileNotFoundError(
                f"Emotion artifacts not found in {artifact_dir}. "
                "Run emotion_pipeline.py first."
            )

        matrix = np.load(matrix_path, allow_pickle=False)
        with ids_path.open(encoding="utf-8") as fh:
            track_ids = json.load(fh)

        if not isinstance(track_ids, list) or not all(
            isinstance(t, str) for t in track_ids
        ):
            raise ValueError("song_ids.json must contain a list of string track IDs.")

        if matrix.ndim != 2 or matrix.shape[0] != len(track_ids):
            raise ValueError(
                f"Embedding matrix rows ({matrix.shape[0]}) do not match "
                f"track ID count ({len(track_ids)})."
            )

        return matrix.astype(np.float32), list(track_ids)
