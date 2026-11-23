"""
Recommendation quality metrics for V-MusicRec evaluation.

Provides vectorized standalone functions and a convenience class
``RecommendationMetrics`` for batch evaluation.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Standalone metric functions
# ---------------------------------------------------------------------------


def precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """
    Precision@K: fraction of top-K recommendations that are relevant.

    Parameters
    ----------
    recommended : np.ndarray
        Ordered array of recommended item IDs.
    relevant : set
        Set of ground-truth relevant item IDs.
    k : int
        Cut-off rank.

    Returns
    -------
    float
        Precision value in [0, 1].
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    top_k = np.asarray(recommended[:k])
    if len(top_k) == 0:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """
    Recall@K: fraction of relevant items that appear in top-K.

    Parameters
    ----------
    recommended : np.ndarray
    relevant : set
    k : int

    Returns
    -------
    float
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant:
        return 0.0
    top_k = np.asarray(recommended[:k])
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def f1_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """
    F1@K: harmonic mean of Precision@K and Recall@K.

    Parameters
    ----------
    recommended : np.ndarray
    relevant : set
    k : int

    Returns
    -------
    float
    """
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    denom = p + r
    return 2.0 * p * r / denom if denom > 0 else 0.0


def ndcg_at_k(
    recommended: np.ndarray,
    relevant: set,
    k: int,
    relevance_scores: dict | None = None,
) -> float:
    """
    Normalized Discounted Cumulative Gain@K.

    Supports binary relevance (default) or graded relevance via
    ``relevance_scores`` dict (item_id → relevance float).

    Parameters
    ----------
    recommended : np.ndarray
        Ordered item IDs (descending score order).
    relevant : set
        Set of relevant item IDs (used for binary or as the domain for graded).
    k : int
        Cut-off rank.
    relevance_scores : dict | None
        If provided, maps item_id → graded relevance. Items not in this dict
        but in ``relevant`` get relevance 1.0; items not in ``relevant`` get 0.

    Returns
    -------
    float
        NDCG value in [0, 1].
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    top_k = list(np.asarray(recommended[:k]))

    def _rel(item) -> float:
        if relevance_scores is not None:
            return float(relevance_scores.get(item, 1.0 if item in relevant else 0.0))
        return 1.0 if item in relevant else 0.0

    dcg = sum(_rel(item) / math.log2(rank + 2) for rank, item in enumerate(top_k))

    # Ideal DCG: sort all relevant items by their relevance score descending
    if relevance_scores is not None:
        ideal_rels = sorted(
            (_rel(item) for item in relevant), reverse=True
        )
    else:
        ideal_rels = [1.0] * len(relevant)

    idcg = sum(
        rel / math.log2(rank + 2) for rank, rel in enumerate(ideal_rels[:k])
    )
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """
    Mean Reciprocal Rank@K.

    Returns 1/rank of the first relevant item in top-K, or 0.

    Parameters
    ----------
    recommended : np.ndarray
    relevant : set
    k : int

    Returns
    -------
    float
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    for rank, item in enumerate(np.asarray(recommended[:k]), start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """
    Hit Rate@K: 1 if any of the top-K recommendations are relevant, else 0.

    Parameters
    ----------
    recommended : np.ndarray
    relevant : set
    k : int

    Returns
    -------
    float
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    top_k = np.asarray(recommended[:k])
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """
    Mean Absolute Error between rating predictions and actuals.

    Parameters
    ----------
    predictions : np.ndarray
    actuals : np.ndarray

    Returns
    -------
    float
    """
    p = np.asarray(predictions, dtype=np.float64)
    a = np.asarray(actuals, dtype=np.float64)
    if p.shape != a.shape:
        raise ValueError("predictions and actuals must have the same shape.")
    return float(np.mean(np.abs(p - a)))


def rmse(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """
    Root Mean Squared Error between rating predictions and actuals.

    Parameters
    ----------
    predictions : np.ndarray
    actuals : np.ndarray

    Returns
    -------
    float
    """
    p = np.asarray(predictions, dtype=np.float64)
    a = np.asarray(actuals, dtype=np.float64)
    if p.shape != a.shape:
        raise ValueError("predictions and actuals must have the same shape.")
    return float(np.sqrt(np.mean((p - a) ** 2)))


# ---------------------------------------------------------------------------
# Class interface
# ---------------------------------------------------------------------------


class RecommendationMetrics:
    """
    Convenience wrapper for computing and aggregating recommendation metrics.

    Parameters
    ----------
    k : int
        Default cut-off rank for all metrics.
    """

    def __init__(self, k: int = 10) -> None:
        if k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = k

    # ------------------------------------------------------------------
    # Single-user
    # ------------------------------------------------------------------

    def compute_user_metrics(
        self,
        recommended: np.ndarray,
        relevant: set,
        relevance_scores: dict | None = None,
    ) -> dict[str, float]:
        """
        Compute all ranking metrics for a single user.

        Parameters
        ----------
        recommended : np.ndarray
            Ordered item IDs.
        relevant : set
            Ground-truth relevant items.
        relevance_scores : dict | None
            Optional graded relevance for NDCG.

        Returns
        -------
        dict[str, float]
        """
        k = self.k
        return {
            "precision": precision_at_k(recommended, relevant, k),
            "recall": recall_at_k(recommended, relevant, k),
            "f1": f1_at_k(recommended, relevant, k),
            "ndcg": ndcg_at_k(recommended, relevant, k, relevance_scores),
            "mrr": mrr_at_k(recommended, relevant, k),
            "hit_rate": hit_rate_at_k(recommended, relevant, k),
        }

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        recommend_fn: Callable,
        train_matrix,
        test_df: pd.DataFrame,
        ground_truth: dict[object, set] | None = None,
    ) -> dict[str, float]:
        """
        Evaluate a recommendation function over all test users.

        Parameters
        ----------
        recommend_fn : Callable
            Signature: ``recommend_fn(user_id, k, seen_items) -> np.ndarray``
            Returns an ordered array of recommended item IDs.
        train_matrix :
            Sparse or dense matrix used to look up seen items (n_users × n_items).
            Must support row indexing if used. Can be None; then seen_items=[].
        test_df : pd.DataFrame
            Must contain at least ``user_id`` and ``item_id`` columns.
        ground_truth : dict[object, set] | None
            If provided, maps user_id → set of relevant item IDs.
            If None, relevant items are taken from test_df per user.

        Returns
        -------
        dict[str, float]
            Averaged metrics across all test users.
        """
        required_cols = {"user_id", "item_id"}
        if not required_cols.issubset(set(test_df.columns)):
            raise ValueError(f"test_df must contain columns: {required_cols}")

        # Build ground truth if not provided
        if ground_truth is None:
            gt: dict[object, set] = (
                test_df.groupby("user_id")["item_id"].apply(set).to_dict()
            )
        else:
            gt = ground_truth

        accum: dict[str, list[float]] = {
            "precision": [],
            "recall": [],
            "f1": [],
            "ndcg": [],
            "mrr": [],
            "hit_rate": [],
        }

        for user_id, relevant in gt.items():
            if not relevant:
                continue
            # Determine seen items from train matrix when available
            seen_items: list = []
            if train_matrix is not None:
                try:
                    from scipy.sparse import issparse
                    if issparse(train_matrix):
                        row = train_matrix.getrow(user_id) if isinstance(user_id, int) else None
                        if row is not None:
                            seen_items = row.indices.tolist()
                    elif isinstance(train_matrix, np.ndarray):
                        seen_items = np.flatnonzero(train_matrix[user_id]).tolist()
                except Exception:  # noqa: BLE001
                    seen_items = []

            try:
                recommended = np.asarray(recommend_fn(user_id, self.k, seen_items))
            except Exception as exc:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).warning(
                    "recommend_fn failed for user %s: %s", user_id, exc
                )
                continue

            user_metrics = self.compute_user_metrics(recommended, relevant)
            for key, val in user_metrics.items():
                accum[key].append(val)

        if not accum["precision"]:
            return {k: 0.0 for k in accum}

        return {key: float(np.mean(vals)) for key, vals in accum.items()}

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def format_report(
        self,
        metrics: dict[str, float],
        model_name: str,
        k: int | None = None,
    ) -> str:
        """
        Format a metrics dict as a pretty-printed table string.

        Parameters
        ----------
        metrics : dict[str, float]
        model_name : str
        k : int | None
            If None, uses self.k.

        Returns
        -------
        str
        """
        cutoff = k if k is not None else self.k
        lines = [
            f"{'=' * 52}",
            f"  Model : {model_name}",
            f"  Cut-off K = {cutoff}",
            f"{'─' * 52}",
            f"  {'Metric':<20} {'Value':>10}",
            f"{'─' * 52}",
        ]
        metric_labels = {
            "precision": f"Precision@{cutoff}",
            "recall": f"Recall@{cutoff}",
            "f1": f"F1@{cutoff}",
            "ndcg": f"NDCG@{cutoff}",
            "mrr": f"MRR@{cutoff}",
            "hit_rate": f"HitRate@{cutoff}",
            "mae": "MAE",
            "rmse": "RMSE",
        }
        for key, val in metrics.items():
            label = metric_labels.get(key, key)
            lines.append(f"  {label:<20} {val:>10.4f}")
        lines.append(f"{'=' * 52}")
        return "\n".join(lines)
