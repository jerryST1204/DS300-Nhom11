"""
vmusicrec.core_engines.content_engine
=======================================

Content-based recommendation engine wrapping and extending the
``ContentBasedRecommender`` implementation in :mod:`vmusicrec.models`.

Classes
-------
ContentEngine
    Fits a TF-IDF / genre content model and exposes both ranked recommendation
    and raw score interfaces for use inside the hybrid RRF engine.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from vmusicrec.models.content_based import ContentBasedRecommender

__all__ = ["ContentEngine"]


class ContentEngine:
    """Content-based recommendation engine backed by TF-IDF and genre features.

    Wraps ``ContentBasedRecommender`` for catalogue-level ``fit`` and exposes:

    * :meth:`recommend_from_items` — ranked DataFrame of similar songs.
    * :meth:`score_all` — raw cosine scores for every catalogue item (used by
      :class:`~vmusicrec.core_engines.hybrid_rrf_engine.HybridRRFEngine`).

    Parameters
    ----------
    genre_weight, text_weight, lyrics_weight:
        Positive scaling factors for the respective TF-IDF / genre feature
        blocks.  Identical to the ``ContentBasedRecommender`` constructor.
    """

    def __init__(
        self,
        genre_weight: float = 1.0,
        text_weight: float = 1.0,
        lyrics_weight: float = 2.0,
    ) -> None:
        for name, val in (
            ("genre_weight", genre_weight),
            ("text_weight", text_weight),
            ("lyrics_weight", lyrics_weight),
        ):
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a finite positive number.")

        self.genre_weight = genre_weight
        self.text_weight = text_weight
        self.lyrics_weight = lyrics_weight

        self._songs: Optional[pd.DataFrame] = None
        self._item_features: Optional[csr_matrix] = None
        self._song_id_to_row: dict[object, int] = {}
        self._model: Optional[ContentBasedRecommender] = None
        self._interactions: Optional[pd.DataFrame] = None
        self._user_history_map: dict[object, list[tuple[int, float]]] = {}

    def set_interactions(self, interactions: pd.DataFrame) -> "ContentEngine":
        """Attach interaction history for user-level scoring and recommendation.

        Parameters
        ----------
        interactions:
            DataFrame with columns ``user_id``, ``song_id``, ``play_count``,
            and optionally ``rating``.

        Returns
        -------
        self
        """
        self._interactions = interactions
        self._user_history_map = {}
        # Pre-group positive history per user for fast scoring
        has_rating = "rating" in interactions.columns
        for user_id, group in interactions.groupby("user_id"):
            sub = group[group["play_count"] > 0]
            if has_rating:
                sub = sub[sub["rating"] >= 4.0]
            if sub.empty:
                continue
            plays = pd.to_numeric(sub["play_count"]).to_numpy(dtype=np.float64)
            weights = np.log1p(plays)
            if has_rating:
                ratings = pd.to_numeric(sub["rating"]).to_numpy(dtype=np.float64)
                weights *= (ratings - 3.0)
            items = sub["song_id"].astype(int).tolist()
            self._user_history_map[user_id] = list(zip(items, weights))
            # Also store string/int conversion
            try:
                self._user_history_map[int(user_id)] = list(zip(items, weights))
            except (ValueError, TypeError):
                pass
            try:
                self._user_history_map[str(user_id)] = list(zip(items, weights))
            except (ValueError, TypeError):
                pass
        return self

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, songs: pd.DataFrame) -> "ContentEngine":
        """Build the item feature matrix from a song catalog DataFrame.

        Uses exactly the same logic as ``ContentBasedRecommender.fit()``:
        genre one-hot with confidence weights, TF-IDF on title+artist, TF-IDF
        on approved lyrics, L2-normalised horizontal stack.

        Parameters
        ----------
        songs:
            Catalog with at least ``song_id`` and ``title``.

        Returns
        -------
        self
        """
        model = ContentBasedRecommender(
            genre_weight=self.genre_weight,
            text_weight=self.text_weight,
            lyrics_weight=self.lyrics_weight,
        ).fit(songs)
        self._songs = model.songs
        self._item_features = model.item_features
        self._song_id_to_row = model._song_id_to_row
        self._model = model

        return self

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------

    def recommend_from_items(
        self,
        seed_song_ids: list[object],
        top_k: int = 10,
        strengths: Optional[list[float]] = None,
        exclude_song_ids: Optional[list[object]] = None,
    ) -> pd.DataFrame:
        """Recommend songs similar to the given seed song IDs.

        Parameters
        ----------
        seed_song_ids:
            List of song IDs (values from the ``song_id`` column).
        top_k:
            Number of recommendations to return.
        strengths:
            Optional per-seed weights (default: uniform).  Must be positive
            and finite.
        exclude_song_ids:
            Additional song IDs to exclude from results (seeds are always
            excluded).

        Returns
        -------
        pd.DataFrame
            Columns: ``score``, ``song_id``, ``title``, ``artist``, plus any
            remaining catalog columns.  Sorted by descending ``score``.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()

        assert self._model is not None
        return self._model.recommend_from_items(
            seed_song_ids,
            top_k=top_k,
            strengths=strengths,
            exclude_song_ids=exclude_song_ids,
        )

    def score_all(
        self,
        target: Any,
        strengths: Optional[list[float]] = None,
    ) -> np.ndarray:
        """Return raw cosine similarity scores for **all** catalogue items.

        Parameters
        ----------
        target:
            Either a list of seed song IDs, or a user ID (requires
            :meth:`set_interactions` to have been called).
        strengths:
            Optional per-seed weights (only used when target is a list of seed IDs).

        Returns
        -------
        np.ndarray
            Shape ``(n_items,)``, dtype ``float64``.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._item_features is not None
        n_items = self._item_features.shape[0]

        # Check if target is a list/sequence of seed song IDs
        if isinstance(target, (list, tuple, np.ndarray, set)):
            seed_song_ids = list(target)
            if not seed_song_ids:
                return np.full(n_items, -np.inf, dtype=np.float64)
            seed_rows = []
            for sid in seed_song_ids:
                if sid in self._song_id_to_row:
                    seed_rows.append(self._song_id_to_row[sid])
            if not seed_rows:
                return np.full(n_items, -np.inf, dtype=np.float64)

            if strengths is None:
                weights = np.ones(len(seed_rows), dtype=np.float64)
            else:
                weights = np.asarray(strengths[:len(seed_rows)], dtype=np.float64)
        else:
            # Target is a user_id
            user_id = target
            history = self._user_history_map.get(user_id)
            if not history:
                return np.full(n_items, -np.inf, dtype=np.float64)
            seed_rows = [self._song_id_to_row[sid] for sid, _ in history if sid in self._song_id_to_row]
            weights = np.asarray([w for sid, w in history if sid in self._song_id_to_row], dtype=np.float64)
            if not seed_rows:
                return np.full(n_items, -np.inf, dtype=np.float64)

        profile = weights @ self._item_features[seed_rows]
        profile = normalize(csr_matrix(profile), norm="l2")
        scores: np.ndarray = (profile @ self._item_features.T).toarray().ravel()
        scores[seed_rows] = -np.inf
        return scores

    def recommend(
        self,
        user_id: Any,
        top_k: int = 10,
        seen_items: Optional[Iterable[int]] = None,
    ) -> np.ndarray:
        """Recommend top-K song IDs for a user based on their listening history.

        Parameters
        ----------
        user_id:
            User identifier.
        top_k:
            Number of items to recommend.
        seen_items:
            Optional iterable of song IDs to exclude.

        Returns
        -------
        np.ndarray
            Array of top_k recommended integer song IDs.
        """
        scores = self.score_all(user_id).copy()
        if seen_items is not None:
            seen_arr = np.asarray(list(seen_items), dtype=np.int64)
            valid_seen = (seen_arr >= 0) & (seen_arr < len(scores))
            scores[seen_arr[valid_seen]] = -np.inf

        candidates = np.flatnonzero(np.isfinite(scores) & (scores > 0))
        if len(candidates) == 0:
            return np.empty(0, dtype=np.int64)
        order = np.argsort(-scores[candidates], kind="stable")
        return candidates[order[:top_k]].astype(np.int64)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def item_features(self) -> csr_matrix:
        """The internal item feature CSR matrix (n_items × n_features).

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._item_features is not None
        return self._item_features

    @property
    def songs(self) -> pd.DataFrame:
        """Catalog DataFrame aligned to the item feature matrix rows."""
        self._check_fitted()
        assert self._songs is not None
        return self._songs

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise RuntimeError if fit() has not been called."""
        if self._item_features is None or self._songs is None:
            raise RuntimeError(
                "ContentEngine is not fitted. Call fit(songs) first."
            )
