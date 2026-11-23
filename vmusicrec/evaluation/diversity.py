"""
Diversity metrics for recommendation list evaluation.

Provides standalone functions and a ``DiversityEvaluator`` class for
computing intra-list diversity, novelty, coverage, and long-tail statistics.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from scipy.sparse import issparse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standalone functions
# ---------------------------------------------------------------------------


def intra_list_diversity(
    recommended: np.ndarray,
    item_features,
    k: int,
) -> float:
    """
    Intra-List Diversity@K (ILD@K).

    Computes the mean pairwise cosine *distance* (1 − cosine_similarity) among
    the top-K recommended items. Higher = more diverse.

    Parameters
    ----------
    recommended : np.ndarray
        Ordered array of item indices (integer row positions into item_features).
    item_features :
        Feature matrix, shape (n_items, n_features). Sparse (scipy) or dense.
    k : int
        Number of top items to consider.

    Returns
    -------
    float
        ILD value in [0, 1]. Returns 0.0 if fewer than 2 items.
    """
    top_k = np.asarray(recommended[:k], dtype=int)
    if len(top_k) < 2:
        return 0.0

    if issparse(item_features):
        vecs = item_features[top_k].toarray().astype(np.float64)
    else:
        vecs = np.asarray(item_features)[top_k].astype(np.float64)

    # L2 normalize rows
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    vecs = vecs / norms

    # Pairwise cosine similarity via matrix product
    sim = vecs @ vecs.T  # shape (k, k)
    k_actual = len(top_k)
    # Sum off-diagonal distances
    total_dist = 0.0
    n_pairs = 0
    for i in range(k_actual):
        for j in range(i + 1, k_actual):
            total_dist += 1.0 - float(sim[i, j])
            n_pairs += 1

    return total_dist / n_pairs if n_pairs > 0 else 0.0


def overlap_rate(list_a: np.ndarray, list_b: np.ndarray, k: int) -> float:
    """
    Fraction of items shared between the top-K of two lists.

    Parameters
    ----------
    list_a : np.ndarray
    list_b : np.ndarray
    k : int

    Returns
    -------
    float
        |intersection(a[:k], b[:k])| / k
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    a_set = set(int(x) for x in np.asarray(list_a[:k]))
    b_set = set(int(x) for x in np.asarray(list_b[:k]))
    return len(a_set & b_set) / k


def long_tail_share(
    recommended: np.ndarray,
    item_popularity: np.ndarray,
    k: int,
    head_fraction: float = 0.2,
) -> float:
    """
    Fraction of top-K recommendations that come from the long tail.

    The "head" is the ``head_fraction`` most popular items; everything else is
    the long tail.

    Parameters
    ----------
    recommended : np.ndarray
        Ordered array of item indices (integer positions).
    item_popularity : np.ndarray
        Popularity count for each item, shape (n_items,).
    k : int
        Cut-off rank.
    head_fraction : float
        Fraction of items (by popularity) that form the head (default 0.2).

    Returns
    -------
    float
        Long-tail share in [0, 1].
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if not 0.0 < head_fraction < 1.0:
        raise ValueError("head_fraction must be strictly between 0 and 1.")

    pop = np.asarray(item_popularity, dtype=np.float64)
    n_head = max(1, int(len(pop) * head_fraction))
    # Items sorted from most popular → least popular; head = top n_head indices
    head_indices = set(np.argsort(-pop, kind="stable")[:n_head].tolist())

    top_k = np.asarray(recommended[:k], dtype=int)
    long_tail_count = sum(1 for idx in top_k if int(idx) not in head_indices)
    return long_tail_count / len(top_k) if len(top_k) > 0 else 0.0


def coverage(
    recommended_all_users: list[np.ndarray],
    n_items: int,
    k: int,
) -> float:
    """
    Catalog coverage: fraction of unique items appearing in any top-K list.

    Parameters
    ----------
    recommended_all_users : list[np.ndarray]
        One array of item indices per user.
    n_items : int
        Total catalog size.
    k : int
        Cut-off rank.

    Returns
    -------
    float
        Coverage in [0, 1].
    """
    if n_items <= 0:
        raise ValueError("n_items must be a positive integer.")
    unique_items: set[int] = set()
    for rec in recommended_all_users:
        for item in np.asarray(rec[:k], dtype=int):
            unique_items.add(int(item))
    return len(unique_items) / n_items


def novelty(
    recommended: np.ndarray,
    item_popularity: np.ndarray,
    k: int,
) -> float:
    """
    Mean self-information novelty@K.

    Novelty = mean_{i ∈ top-k} [-log2(p(i))] where p(i) = popularity_rank / n_items.
    Items with rank 1 (most popular) have popularity p=1/n and low novelty;
    items ranked at the bottom have high novelty.

    Parameters
    ----------
    recommended : np.ndarray
        Ordered array of item indices (integer positions).
    item_popularity : np.ndarray
        Popularity count for each item, shape (n_items,).
    k : int
        Cut-off rank.

    Returns
    -------
    float
        Mean novelty in nats (base-2 bits).
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    pop = np.asarray(item_popularity, dtype=np.float64)
    n_items = len(pop)
    if n_items == 0:
        return 0.0

    # Popularity rank: rank 1 = most popular. Ties share the same rank.
    # p(i) = rank_i / n_items  (so most popular → p ≈ 1/n → high popularity, low novelty)
    sorted_idx = np.argsort(-pop, kind="stable")
    rank_of = np.empty(n_items, dtype=np.float64)
    rank_of[sorted_idx] = np.arange(1, n_items + 1, dtype=np.float64)

    top_k = np.asarray(recommended[:k], dtype=int)
    novel_sum = 0.0
    count = 0
    for idx in top_k:
        idx = int(idx)
        if 0 <= idx < n_items:
            p_i = rank_of[idx] / n_items
            # Clip to avoid log(0)
            novel_sum += -np.log2(np.clip(p_i, 1e-10, 1.0))
            count += 1

    return novel_sum / count if count > 0 else 0.0


# ---------------------------------------------------------------------------
# Class interface
# ---------------------------------------------------------------------------


class DiversityEvaluator:
    """
    Evaluate beyond-accuracy diversity metrics for a recommendation system.

    Parameters
    ----------
    item_features :
        Feature matrix (sparse or dense), shape (n_items, n_features).
        Used for ILD computation.
    item_popularity : np.ndarray
        Popularity array, shape (n_items,).
    k : int
        Default cut-off rank.
    """

    def __init__(
        self,
        item_features,
        item_popularity: np.ndarray,
        k: int = 10,
    ) -> None:
        self.item_features = item_features
        self.item_popularity = np.asarray(item_popularity, dtype=np.float64)
        self.k = k

    # ------------------------------------------------------------------
    # Single-user
    # ------------------------------------------------------------------

    def evaluate_user(self, recommended: np.ndarray) -> dict[str, float]:
        """
        Compute diversity metrics for a single user's recommendation list.

        Parameters
        ----------
        recommended : np.ndarray
            Ordered array of item indices.

        Returns
        -------
        dict[str, float]
            Keys: ild, long_tail_share, novelty.
        """
        return {
            "ild": intra_list_diversity(recommended, self.item_features, self.k),
            "long_tail_share": long_tail_share(
                recommended, self.item_popularity, self.k
            ),
            "novelty": novelty(recommended, self.item_popularity, self.k),
        }

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        recommend_fn: Callable,
        user_ids: np.ndarray,
        train_matrix,
    ) -> dict[str, float]:
        """
        Compute averaged diversity metrics over multiple users.

        Parameters
        ----------
        recommend_fn : Callable
            Signature: ``recommend_fn(user_id, k, seen_items) -> np.ndarray``
        user_ids : np.ndarray
            Array of user IDs to evaluate.
        train_matrix :
            Interaction matrix used to look up seen items.

        Returns
        -------
        dict[str, float]
            Averaged ild, long_tail_share, novelty + coverage.
        """
        all_recs: list[np.ndarray] = []
        accum: dict[str, list[float]] = {
            "ild": [],
            "long_tail_share": [],
            "novelty": [],
        }

        for user_id in user_ids:
            seen_items: list = []
            if train_matrix is not None:
                try:
                    from scipy.sparse import issparse as _issparse
                    if _issparse(train_matrix):
                        row = train_matrix[int(user_id)]
                        seen_items = row.indices.tolist()
                    elif isinstance(train_matrix, np.ndarray):
                        seen_items = np.flatnonzero(train_matrix[int(user_id)]).tolist()
                except Exception:  # noqa: BLE001
                    seen_items = []

            try:
                rec = np.asarray(recommend_fn(user_id, self.k, seen_items))
            except Exception as exc:  # noqa: BLE001
                logger.warning("recommend_fn failed for user %s: %s", user_id, exc)
                continue

            all_recs.append(rec)
            user_div = self.evaluate_user(rec)
            for key, val in user_div.items():
                accum[key].append(val)

        result = {key: float(np.mean(vals)) if vals else 0.0 for key, vals in accum.items()}
        result["coverage"] = coverage(all_recs, len(self.item_popularity), self.k)
        return result

    # ------------------------------------------------------------------
    # Emotion vs. baseline comparison
    # ------------------------------------------------------------------

    def emotion_diversity_comparison(
        self,
        baseline_recs: list[np.ndarray],
        emotion_recs: list[np.ndarray],
    ) -> dict[str, float]:
        """
        Compare diversity between baseline and emotion-augmented recommendation lists.

        Parameters
        ----------
        baseline_recs : list[np.ndarray]
            One recommendation list per user from the baseline model.
        emotion_recs : list[np.ndarray]
            One recommendation list per user from the emotion model.

        Returns
        -------
        dict[str, float]
            Keys: baseline_mean_ild, emotion_mean_ild, ild_gain,
                  mean_overlap_rate, baseline_novelty, emotion_novelty.
        """
        if len(baseline_recs) != len(emotion_recs):
            raise ValueError(
                "baseline_recs and emotion_recs must have the same length."
            )

        b_ilds, e_ilds, overlaps, b_novs, e_novs = [], [], [], [], []

        for b_rec, e_rec in zip(baseline_recs, emotion_recs):
            b_arr = np.asarray(b_rec)
            e_arr = np.asarray(e_rec)

            b_ilds.append(intra_list_diversity(b_arr, self.item_features, self.k))
            e_ilds.append(intra_list_diversity(e_arr, self.item_features, self.k))
            overlaps.append(overlap_rate(b_arr, e_arr, self.k))
            b_novs.append(novelty(b_arr, self.item_popularity, self.k))
            e_novs.append(novelty(e_arr, self.item_popularity, self.k))

        baseline_ild_mean = float(np.mean(b_ilds)) if b_ilds else 0.0
        emotion_ild_mean = float(np.mean(e_ilds)) if e_ilds else 0.0

        return {
            "baseline_mean_ild": baseline_ild_mean,
            "emotion_mean_ild": emotion_ild_mean,
            "ild_gain": emotion_ild_mean - baseline_ild_mean,
            "mean_overlap_rate": float(np.mean(overlaps)) if overlaps else 0.0,
            "baseline_novelty": float(np.mean(b_novs)) if b_novs else 0.0,
            "emotion_novelty": float(np.mean(e_novs)) if e_novs else 0.0,
        }
