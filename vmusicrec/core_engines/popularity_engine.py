"""
vmusicrec.core_engines.popularity_engine
=========================================

Popularity-based recommendation engine using Bayesian-smoothed play-count
scores or percentile-ranked catalog metadata (view/like counts).

Classes
-------
PopularityEngine
    Fits on interaction data or catalog metadata and returns top-K popular
    items for any user (popularity is global, not personalised).
"""

from __future__ import annotations

from numbers import Integral
from typing import Optional

import numpy as np
import pandas as pd

__all__ = ["PopularityEngine"]


class PopularityEngine:
    """Global popularity-based recommender.

    Supports two fitting modes:

    1. **Interaction-based** (:meth:`fit`): Bayesian-smoothed rating × log(plays),
       replicating ``PopularityBasedRecommendation`` from the existing codebase.
    2. **Metadata-based** (:meth:`fit_from_catalog`): Percentile-rank of
       ``view_count`` and ``like_count``, replicating ``_metadata_popularity``
       from ``model_bundle.py``.

    Parameters
    ----------
    prior_strength:
        Strength of the Bayesian prior (pseudo-counts) applied when smoothing
        per-item ratings toward the global mean.  Higher values shrink sparse
        items more toward the mean.  Must be a finite non-negative number.
    """

    def __init__(self, prior_strength: float = 10.0) -> None:
        if not np.isfinite(prior_strength) or prior_strength < 0:
            raise ValueError("prior_strength must be finite and non-negative.")
        self.prior_strength: float = float(prior_strength)
        self._scores: Optional[np.ndarray] = None
        self._n_items: int = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        interactions: pd.DataFrame,
        n_items: Optional[int] = None,
    ) -> "PopularityEngine":
        """Fit from an interaction DataFrame.

        Computes a Bayesian-smoothed popularity score for each item:

        .. code-block::

            smoothed_rating_i = (Σ_u play_{ui} · r_{ui} + C · μ)
                                 / (Σ_u play_{ui} + C)
            score_i = smoothed_rating_i · log1p(Σ_u play_{ui})

        where ``C`` is ``prior_strength`` and ``μ`` is the global
        play-count-weighted mean rating.  Items with no plays receive a score
        of zero.

        Parameters
        ----------
        interactions:
            DataFrame with at least ``song_id`` and ``play_count`` columns.
            An optional ``rating`` column (values in [1, 5]) is used to weight
            the Bayesian smoothing; when absent every interaction is treated as
            rating 3.0.
        n_items:
            Total item count.  Inferred from ``max(song_id) + 1`` when ``None``.

        Returns
        -------
        self
        """
        required = {"song_id", "play_count"}
        missing = required - set(interactions.columns)
        if missing:
            raise ValueError(
                f"interactions is missing columns: {', '.join(sorted(missing))}"
            )
        if interactions.empty:
            raise ValueError("interactions must contain at least one row.")

        item_ids = pd.to_numeric(interactions["song_id"], errors="raise").to_numpy(
            dtype=np.float64
        )
        play_counts = pd.to_numeric(interactions["play_count"], errors="raise").to_numpy(
            dtype=np.float64
        )
        if (
            not np.isfinite(item_ids).all()
            or (item_ids < 0).any()
            or (item_ids % 1 != 0).any()
        ):
            raise ValueError("song_id must contain non-negative integers.")
        if not np.isfinite(play_counts).all() or (play_counts <= 0).any():
            raise ValueError("play_count must contain finite positive values.")

        if "rating" in interactions.columns:
            ratings = pd.to_numeric(interactions["rating"], errors="raise").to_numpy(
                dtype=np.float64
            )
            if (
                not np.isfinite(ratings).all()
                or (ratings < 1).any()
                or (ratings > 5).any()
            ):
                raise ValueError("rating must contain values within [1, 5].")
        else:
            ratings = np.full(len(interactions), 3.0, dtype=np.float64)

        observed_items = item_ids.astype(np.int64)
        inferred_n = int(observed_items.max()) + 1
        if n_items is None:
            n_items = inferred_n
        if (
            isinstance(n_items, bool)
            or not isinstance(n_items, Integral)
            or n_items < inferred_n
        ):
            raise ValueError("n_items must include every observed song_id.")

        total_plays = np.bincount(
            observed_items, weights=play_counts, minlength=int(n_items)
        )
        weighted_rating_sum = np.bincount(
            observed_items, weights=play_counts * ratings, minlength=int(n_items)
        )
        global_mean = float(np.average(ratings, weights=play_counts))
        denom = total_plays + self.prior_strength
        smoothed_rating = np.divide(
            weighted_rating_sum + self.prior_strength * global_mean,
            denom,
            out=np.full(int(n_items), global_mean, dtype=np.float64),
            where=denom > 0,
        )

        self._scores = np.zeros(int(n_items), dtype=np.float64)
        observed_mask = total_plays > 0
        self._scores[observed_mask] = (
            smoothed_rating[observed_mask] * np.log1p(total_plays[observed_mask])
        )
        self._n_items = int(n_items)
        return self

    def fit_from_catalog(self, catalog: pd.DataFrame) -> "PopularityEngine":
        """Fit from catalog metadata using percentile-ranked view/like counts.

        Replicates the ``_metadata_popularity`` helper in ``model_bundle.py``.
        Each of ``view_count`` and ``like_count`` is ranked independently;
        the ranks are averaged per song.  Songs without valid metadata get
        ``-inf`` scores (they are skipped by :meth:`recommend`).

        Parameters
        ----------
        catalog:
            DataFrame with optional ``view_count`` and / or ``like_count``
            columns.  At least one must be present and have valid data.

        Returns
        -------
        self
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
                ranks.loc[valid] = (
                    values.loc[valid].rank(method="average") - 1
                ) / (n_valid - 1)
            component_scores.append(ranks.to_numpy(dtype=np.float64))

        if not component_scores:
            self._scores = np.full(len(catalog), -np.inf, dtype=np.float64)
        else:
            matrix = np.vstack(component_scores)
            finite_mask = np.isfinite(matrix)
            counts = finite_mask.sum(axis=0)
            self._scores = np.divide(
                np.nansum(matrix, axis=0),
                counts,
                out=np.full(len(catalog), -np.inf, dtype=np.float64),
                where=counts > 0,
            )
        self._n_items = len(catalog)
        return self

    # ------------------------------------------------------------------
    # Scoring / recommendation
    # ------------------------------------------------------------------

    def score(self, song_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """Return raw popularity scores for the given song indices.

        Parameters
        ----------
        song_ids:
            Integer indices to query.  When ``None``, scores for **all** items
            are returned.

        Returns
        -------
        np.ndarray
            1-D array of float64 scores.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted yet.
        """
        self._check_fitted()
        assert self._scores is not None  # narrowing
        if song_ids is None:
            return self._scores.copy()
        idx = np.asarray(song_ids, dtype=np.int64)
        if (idx < 0).any() or (idx >= self._n_items).any():
            raise ValueError("song_ids contains indices outside the catalog range.")
        return self._scores[idx]

    def recommend(
        self,
        user_id: object,
        top_k: int = 10,
        seen_items: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return the top-K most popular unseen item indices.

        Parameters
        ----------
        user_id:
            Accepted for interface compatibility; ignored (popularity is not
            personalised).
        top_k:
            Number of items to return.
        seen_items:
            Array of item indices to exclude from the results.

        Returns
        -------
        np.ndarray
            1-D array of item indices sorted by descending popularity score.
        """
        del user_id  # popularity is global
        self._check_fitted()
        assert self._scores is not None
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        scores = self._scores.copy()
        if seen_items is not None:
            seen = np.asarray(list(seen_items), dtype=np.int64)
            if seen.size > 0:
                if (seen < 0).any() or (seen >= self._n_items).any():
                    raise ValueError("seen_items contains an index outside the catalog.")
                scores[seen] = -np.inf

        candidates = np.flatnonzero(scores > -np.inf)
        order = np.argsort(-scores[candidates], kind="stable")
        return candidates[order[: int(top_k)]].astype(np.int64, copy=False)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise RuntimeError if the engine has not been fitted."""
        if self._scores is None:
            raise RuntimeError(
                "PopularityEngine is not fitted. Call fit() or fit_from_catalog() first."
            )
