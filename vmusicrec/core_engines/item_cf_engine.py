"""
vmusicrec.core_engines.item_cf_engine
=======================================

Item-based Collaborative Filtering engine wrapping
:class:`vmusicrec.models.ItemBasedCF` with an extended interface
suitable for the hybrid RRF engine.

Classes
-------
ItemCFEngine
    Wraps ``ItemBasedCF`` and adds a ``score_all`` method for use in
    :class:`~vmusicrec.core_engines.hybrid_rrf_engine.HybridRRFEngine`.
"""

from __future__ import annotations

from numbers import Integral
from typing import Optional

import numpy as np

from vmusicrec.models.item_based_cf import ItemBasedCF

__all__ = ["ItemCFEngine"]


class ItemCFEngine:
    """Item-based CF engine backed by cosine item–item similarity.

    Re-exports the ``ItemBasedCF`` model with a consistent interface that
    includes ``score_all(user_id)`` for use inside
    :class:`~vmusicrec.core_engines.hybrid_rrf_engine.HybridRRFEngine`.

    Parameters
    ----------
    k:
        Maximum number of nearest-neighbour items used when scoring each
        candidate item for a given user.
    """

    def __init__(self, k: int = 60) -> None:
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = int(k)
        self._model: Optional[ItemBasedCF] = None  # type: ignore[type-arg]

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, train_matrix: object) -> "ItemCFEngine":
        """Fit the item-based CF model on a user-item interaction matrix.

        Parameters
        ----------
        train_matrix:
            Dense or sparse matrix of shape ``(n_users, n_items)`` containing
            play counts (0 = no interaction; must be non-negative).

        Returns
        -------
        self

        Raises
        ------
        RuntimeError
            If fitting the underlying model fails.
        """
        model = ItemBasedCF(k=self.k)
        model.fit(train_matrix)
        self._model = model
        return self

    # ------------------------------------------------------------------
    # Scoring / recommendation
    # ------------------------------------------------------------------

    def score_all(self, user_id: int) -> np.ndarray:
        """Return CF scores for **all** items for a given user.

        Delegates to ``ItemBasedCF.predict_all()``.  Items the user has
        already interacted with receive a positive score (they are *not*
        filtered here — filtering is left to the caller).

        Parameters
        ----------
        user_id:
            0-based integer row index in the training matrix.

        Returns
        -------
        np.ndarray
            Shape ``(n_items,)``, dtype ``float64``.
            Items without any CF evidence receive a score of 0.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._model is not None
        return self._model.predict_all(int(user_id))

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        seen_items: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return the top-K unseen items for a user according to CF scores.

        Parameters
        ----------
        user_id:
            0-based user index.
        top_k:
            Number of items to return.
        seen_items:
            Additional item indices to exclude beyond those in the training
            matrix.

        Returns
        -------
        np.ndarray
            1-D int64 array of item indices sorted by descending CF score.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._model is not None
        return self._model.recommend(int(user_id), top_k=int(top_k), seen_items=seen_items)

    def predict(self, user_id: int, item_id: int) -> float:
        """Return the CF score for a single (user, item) pair.

        Parameters
        ----------
        user_id, item_id:
            0-based indices.

        Returns
        -------
        float
        """
        self._check_fitted()
        assert self._model is not None
        return float(self._model.predict(int(user_id), int(item_id)))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def similarity_matrix(self) -> np.ndarray:
        """Item–item cosine similarity matrix, shape ``(n_items, n_items)``.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._model is not None
        return self._model.similarity_

    @property
    def n_users(self) -> int:
        """Number of users in the fitted training matrix."""
        self._check_fitted()
        assert self._model is not None
        return int(self._model.n_users_)

    @property
    def n_items(self) -> int:
        """Number of items in the fitted training matrix."""
        self._check_fitted()
        assert self._model is not None
        return int(self._model.n_items_)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise RuntimeError if fit() has not been called."""
        if self._model is None:
            raise RuntimeError(
                "ItemCFEngine is not fitted. Call fit(train_matrix) first."
            )
