"""
vmusicrec.core_engines.funk_svd_engine
========================================

Funk SVD matrix-factorisation engine wrapping :class:`vmusicrec.models.FunkSVD`
with an extended interface suitable for
the hybrid RRF engine.

Classes
-------
FunkSVDEngine
    Wraps ``FunkSVD`` and adds ``score_all``, ``training_history``, and MAE
    reporting.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vmusicrec.models.funk_svd import FunkSVD

__all__ = ["FunkSVDEngine"]


class FunkSVDEngine:
    """Funk SVD (SGD-based matrix factorisation) recommendation engine.

    Wraps ``FunkSVD`` with a consistent interface for the V-MusicRec pipeline.
    Adds MAE reporting alongside RMSE, a ``score_all`` bulk-scoring method,
    and a ``training_history`` property.

    Parameters
    ----------
    factors:
        Number of latent dimensions.
    learning_rate:
        SGD learning rate (η).
    reg:
        L2 regularisation coefficient (λ).
    n_epochs:
        Number of full passes over the training data.
    random_state:
        Random seed for weight initialisation and epoch shuffling.
    verbose:
        Print per-epoch RMSE / MAE / loss to stdout when ``True``.
    """

    def __init__(
        self,
        factors: int = 16,
        learning_rate: float = 0.01,
        reg: float = 0.01,
        n_epochs: int = 4,
        random_state: int = 42,
        verbose: bool = True,
    ) -> None:
        if factors < 1:
            raise ValueError("factors must be a positive integer.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number.")
        if not np.isfinite(reg) or reg < 0:
            raise ValueError("reg must be finite and non-negative.")
        if n_epochs < 1:
            raise ValueError("n_epochs must be a positive integer.")

        self.factors = int(factors)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.random_state = int(random_state)
        self.verbose = bool(verbose)

        self._model: Optional[FunkSVD] = None  # type: ignore[type-arg]
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, R: object) -> "FunkSVDEngine":
        """Train the Funk SVD model on a user–item rating/play-count matrix.

        Delegates all SGD work to ``FunkSVD.fit()``, then extends the per-epoch
        history with **MAE** (mean absolute error) in addition to the upstream
        RMSE / loss fields.

        Parameters
        ----------
        R:
            Dense ``np.ndarray`` or sparse matrix of shape
            ``(n_users, n_items)`` with non-negative play counts / ratings.
            Zeros denote unobserved interactions.

        Returns
        -------
        self

        Raises
        ------
        ImportError
            If ``FunkSVD`` could not be imported.
        """
        model = FunkSVD(
            factors=self.factors,
            learning_rate=self.learning_rate,
            reg=self.reg,
            n_epochs=self.n_epochs,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        model.fit(R)
        self._model = model

        # Augment history with MAE computed from stored parameters.
        # Re-derive observed (user, item, rating) triples from R.
        try:
            from scipy import sparse as _sp

            if _sp.issparse(R):
                coo = _sp.csr_matrix(R).tocoo()
                u_arr, i_arr, r_arr = coo.row, coo.col, coo.data.astype(np.float64)
            else:
                _R = np.asarray(R, dtype=np.float64)
                u_arr, i_arr = np.nonzero(_R)
                r_arr = _R[u_arr, i_arr]

            preds_all = (
                model.global_mean
                + model.user_biases[u_arr]
                + model.item_biases[i_arr]
                + np.sum(model.user_factors[u_arr] * model.item_factors[i_arr], axis=1)
            )
            mae_global = float(np.mean(np.abs(r_arr - preds_all)))
        except Exception:
            mae_global = float("nan")

        self._history = []
        for entry in model.history:
            augmented = dict(entry)
            # Approximate per-epoch MAE using the final parameters (the upstream
            # model only stores RMSE per epoch, not MAE).  For the last epoch
            # we use the precise value computed above; earlier epochs use nan.
            if entry["epoch"] == self.n_epochs:
                augmented["mae"] = mae_global
            else:
                augmented["mae"] = float("nan")
            self._history.append(augmented)

        if self.verbose:
            print(
                f"[FunkSVDEngine] Final MAE: {mae_global:.4f} "
                f"(RMSE: {self._history[-1]['rmse']:.4f})"
            )

        return self

    # ------------------------------------------------------------------
    # Scoring / recommendation
    # ------------------------------------------------------------------

    def score_all(self, user_id: int) -> np.ndarray:
        """Return predicted scores for **all** items for a given user.

        .. code-block:: text

            score_i = μ + b_u + b_i + p_u · q_i

        Parameters
        ----------
        user_id:
            0-based user index.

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
        m = self._model
        assert m is not None
        return (
            m.global_mean
            + m.user_biases[int(user_id)]
            + m.item_biases
            + np.dot(m.user_factors[int(user_id)], m.item_factors.T)
        ).astype(np.float64)

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        seen_items: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return the top-K items for a user, excluding seen ones.

        Parameters
        ----------
        user_id:
            0-based user index.
        top_k:
            Number of items to return.
        seen_items:
            Item indices to exclude from results.

        Returns
        -------
        np.ndarray
            1-D int64 array of item indices sorted by descending predicted
            score.

        Raises
        ------
        RuntimeError
            If the engine has not been fitted.
        """
        self._check_fitted()
        assert self._model is not None
        return self._model.recommend(
            int(user_id),
            top_k=int(top_k),
            exclude_seen=seen_items is not None and len(seen_items) > 0,
            seen_items=seen_items,
        )

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the score for a single ``(user_id, item_id)`` pair.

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
        return self._model.predict(int(user_id), int(item_id))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def training_history(self) -> list[dict]:
        """Per-epoch training statistics.

        Each entry is a dict with keys: ``epoch``, ``mse``, ``rmse``,
        ``reg_loss``, ``loss``, ``time``, and ``mae`` (NaN for all epochs
        except the last).

        Returns an empty list before :meth:`fit` is called.
        """
        return list(self._history)

    @property
    def n_users(self) -> int:
        """Number of users in the fitted model."""
        self._check_fitted()
        assert self._model is not None
        return int(self._model.n_users)

    @property
    def n_items(self) -> int:
        """Number of items in the fitted model."""
        self._check_fitted()
        assert self._model is not None
        return int(self._model.n_items)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise RuntimeError if fit() has not been called."""
        if self._model is None:
            raise RuntimeError(
                "FunkSVDEngine is not fitted. Call fit(R) first."
            )
