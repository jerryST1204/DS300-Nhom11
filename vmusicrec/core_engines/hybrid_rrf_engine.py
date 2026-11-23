"""
vmusicrec.core_engines.hybrid_rrf_engine
==========================================

Hybrid recommendation engine implementing Reciprocal Rank Fusion (RRF).

Fuses per-engine ranked lists into a single ranked output:

.. math::

    \\text{RRF}(d) = \\sum_{r \\in \\text{engines}}
        \\frac{w_r}{k + \\text{rank}_r(d)}

where :math:`k = 60` is the standard RRF constant and :math:`w_r` is a
configurable per-engine weight.

Classes
-------
HybridRRFEngine
    Registers multiple scoring engines, fuses their rankings via weighted RRF,
    and returns top-K recommendations with per-engine component scores.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

__all__ = ["HybridRRFEngine"]

# Default weights chosen to reflect practical system tuning.
_DEFAULT_WEIGHTS: dict[str, float] = {
    "content": 2.0,
    "funk_svd": 0.1,
    "item_cf": 3.0,
    "popularity": 0.25,
}


class HybridRRFEngine:
    """Hybrid recommender using Reciprocal Rank Fusion.

    Engines are registered via :meth:`register_engine`.  Each engine must
    expose either a ``score_all(user_id) -> np.ndarray`` method (for
    CF / content engines) or a ``score(song_ids=None) -> np.ndarray`` method
    (for :class:`~vmusicrec.core_engines.popularity_engine.PopularityEngine`).

    Parameters
    ----------
    k:
        RRF constant (default: 60).  Higher values reduce the advantage of
        top-ranked items over lower-ranked ones.
    weights:
        Dict mapping engine names to positive weight scalars.  Engines with
        no explicit entry fall back to ``1.0``.  Pass ``None`` to use the
        built-in defaults (content=2.0, funk_svd=0.1, item_cf=3.0,
        popularity=0.25).

    Examples
    --------
    >>> engine = HybridRRFEngine()
    >>> engine.register_engine("content", content_eng)
    >>> engine.register_engine("item_cf", item_cf_eng)
    >>> engine.register_engine("popularity", pop_eng)
    >>> recs = engine.recommend(user_id=42, top_k=10)
    """

    def __init__(
        self,
        k: int = 60,
        weights: Optional[dict[str, float]] = None,
    ) -> None:
        if k < 1:
            raise ValueError("RRF constant k must be a positive integer.")
        self.k = int(k)
        self._weights: dict[str, float] = dict(_DEFAULT_WEIGHTS)
        if weights is not None:
            for name, w in weights.items():
                if not np.isfinite(w) or w <= 0:
                    raise ValueError(
                        f"Weight for engine '{name}' must be finite and positive."
                    )
                self._weights[name] = float(w)

        # Ordered dict: name → (engine_object, weight)
        self._engines: dict[str, tuple[Any, float]] = {}

    # ------------------------------------------------------------------
    # Engine registration
    # ------------------------------------------------------------------

    def register_engine(
        self,
        name: str,
        engine: Any,
        weight: Optional[float] = None,
    ) -> "HybridRRFEngine":
        """Register a scoring engine under the given name.

        Parameters
        ----------
        name:
            Unique string identifier (e.g. ``'content'``, ``'item_cf'``).
        engine:
            Any fitted engine that exposes ``score_all(user_id)`` **or**
            ``score(song_ids=None)``.
        weight:
            Positive RRF weight.  When ``None``, the value from *weights*
            passed to ``__init__`` is used, falling back to ``1.0``.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If the engine lacks the required scoring interface.
        """
        if not hasattr(engine, "score_all") and not hasattr(engine, "score"):
            raise ValueError(
                f"Engine '{name}' must expose 'score_all(user_id)' or 'score()'."
            )
        if weight is None:
            weight = self._weights.get(name, 1.0)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"Weight for engine '{name}' must be finite and positive.")
        self._engines[name] = (engine, float(weight))
        return self

    # ------------------------------------------------------------------
    # Core recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        top_k: int = 10,
        seen_items: Optional[np.ndarray] = None,
        n_candidates: int = 500,
    ) -> pd.DataFrame:
        """Fuse engine rankings via weighted RRF and return the top-K items.

        Algorithm
        ---------
        1. For each registered engine, obtain a score vector over all items.
        2. Rank items per engine: highest score → rank 1.  Items with ``-inf``
           or ``0`` score receive rank = n_items (worst possible).
        3. Compute RRF score per item:
           ``RRF(d) = Σ_engine  w / (k + rank(d))``
        4. Apply filter masking: set RRF score to ``-inf`` for *seen_items*.
        5. Return the top-K items as a DataFrame with columns
           ``[rank, song_id, rrf_score, <engine_scores>...]``.

        Parameters
        ----------
        user_id:
            User identifier accepted by the CF engines' ``score_all`` method.
            Ignored by popularity-only engines.
        top_k:
            Number of items to return.
        seen_items:
            Item indices to exclude from results.
        n_candidates:
            Maximum number of candidates to consider before final ranking.
            Set to ``None`` or a large number to consider all items.

        Returns
        -------
        pd.DataFrame
            Columns: ``rank`` (1-based), ``song_id``, ``rrf_score``, plus one
            column per registered engine with the raw score.

        Raises
        ------
        RuntimeError
            If no engines have been registered.
        """
        if not self._engines:
            raise RuntimeError("No engines registered. Call register_engine() first.")
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        engine_scores: dict[str, np.ndarray] = self._collect_scores(user_id)
        valid_lengths = [s.shape[0] for s in engine_scores.values() if s.shape[0] > 0]
        if not valid_lengths:
            raise RuntimeError("All registered engines returned empty score arrays.")
        n_items = max(valid_lengths)

        rrf_scores = np.zeros(n_items, dtype=np.float64)
        for name, scores in engine_scores.items():
            if scores.shape[0] != n_items:
                continue
            _, weight = self._engines[name]
            # Items with score ≤ 0 or -inf get the worst rank.
            valid = np.isfinite(scores) & (scores > 0)
            ranks = np.full(n_items, n_items, dtype=np.float64)
            if valid.any():
                # Rank 1 = highest score.
                order = np.argsort(-scores[valid], kind="stable")
                ranked_indices = np.flatnonzero(valid)[order]
                ranks[ranked_indices] = np.arange(1, len(ranked_indices) + 1, dtype=np.float64)
            rrf_scores += weight / (self.k + ranks)

        # Apply seen-items mask.
        if seen_items is not None and len(seen_items) > 0:
            seen_arr = np.asarray(list(seen_items), dtype=np.int64)
            valid_seen = (seen_arr >= 0) & (seen_arr < n_items)
            rrf_scores[seen_arr[valid_seen]] = -np.inf

        # Select candidates.
        finite_mask = np.isfinite(rrf_scores)
        candidates = np.flatnonzero(finite_mask)
        if n_candidates is not None and len(candidates) > n_candidates:
            # Pre-select top n_candidates by RRF score before final sort.
            partial = np.argpartition(-rrf_scores[candidates], n_candidates)[:n_candidates]
            candidates = candidates[partial]

        order = np.argsort(-rrf_scores[candidates], kind="stable")
        top_indices = candidates[order[:top_k]]

        rows = []
        for rank_pos, song_id in enumerate(top_indices, start=1):
            row: dict[str, Any] = {
                "rank": rank_pos,
                "song_id": int(song_id),
                "rrf_score": float(rrf_scores[song_id]),
            }
            for name, scores in engine_scores.items():
                row[f"{name}_score"] = float(scores[song_id])
            rows.append(row)

        return pd.DataFrame(rows)

    def recommend_from_candidates(
        self,
        user_id: Any,
        top_k: int = 10,
        seen_items: Optional[Any] = None,
        candidate_k: int = 30,
    ) -> np.ndarray:
        """Candidate-based Reciprocal Rank Fusion matching the benchmark notebook.

        Calls ``recommend(user_id, candidate_k, seen_items)`` on each registered engine,
        then fuses candidate ranks:
            fused_score(d) = Σ_engine  w_e / (k + rank_e(d))

        Parameters
        ----------
        user_id:
            User identifier.
        top_k:
            Number of recommendations to return.
        seen_items:
            Items to exclude.
        candidate_k:
            Number of top candidates each engine contributes (default: 30).

        Returns
        -------
        np.ndarray
            1-D array of recommended song IDs.
        """
        fused_scores: dict[int, float] = {}
        for name, (engine, weight) in self._engines.items():
            if not hasattr(engine, "recommend"):
                continue
            try:
                ranked_items = engine.recommend(user_id, top_k=candidate_k, seen_items=seen_items)
                if isinstance(ranked_items, pd.DataFrame):
                    ranked_ids = ranked_items["song_id"].tolist()
                else:
                    ranked_ids = list(ranked_items)
            except Exception:
                continue

            for rank, song_id in enumerate(ranked_ids, start=1):
                sid = int(song_id)
                fused_scores[sid] = fused_scores.get(sid, 0.0) + (weight / (self.k + rank))

        ranked_ids = sorted(
            fused_scores,
            key=lambda sid: (-fused_scores[sid], sid),
        )
        return np.asarray(ranked_ids[:top_k], dtype=np.int64)

    def recommend_new_user(
        self,
        seed_song_ids: list[object],
        catalog_songs: pd.DataFrame,
        top_k: int = 10,
        exclude_song_ids: Optional[list[object]] = None,
    ) -> pd.DataFrame:
        """Recommend for a user without CF history using content + popularity.

        Only engines named ``'content'`` and ``'popularity'`` are used.  When
        neither is registered a ``RuntimeError`` is raised.

        Parameters
        ----------
        seed_song_ids:
            Song IDs the new user expressed positive interest in.
        catalog_songs:
            Full catalog DataFrame with a ``song_id`` column whose row
            positions align with the popularity engine's score vector.
        top_k:
            Number of recommendations to return.
        exclude_song_ids:
            Song IDs to exclude from results (seeds are always excluded).

        Returns
        -------
        pd.DataFrame
            Columns: ``rank``, ``song_id``, ``rrf_score``, plus available
            component score columns.

        Raises
        ------
        RuntimeError
            If neither ``'content'`` nor ``'popularity'`` engine is registered.
        """
        relevant = {
            name: (eng, w)
            for name, (eng, w) in self._engines.items()
            if name in ("content", "popularity")
        }
        if not relevant:
            raise RuntimeError(
                "recommend_new_user requires at least one of 'content' or "
                "'popularity' engines to be registered."
            )

        n_items = len(catalog_songs)
        rrf_scores = np.zeros(n_items, dtype=np.float64)
        component: dict[str, np.ndarray] = {}

        for name, (engine, weight) in relevant.items():
            if name == "content":
                if not seed_song_ids:
                    scores = np.zeros(n_items, dtype=np.float64)
                else:
                    try:
                        scores = engine.score_all(list(seed_song_ids))
                    except Exception:
                        scores = np.zeros(n_items, dtype=np.float64)
            else:  # popularity
                try:
                    scores = engine.score()
                except Exception:
                    scores = np.zeros(n_items, dtype=np.float64)

            component[name] = scores
            valid = np.isfinite(scores) & (scores > 0)
            ranks = np.full(n_items, n_items, dtype=np.float64)
            if valid.any():
                order = np.argsort(-scores[valid], kind="stable")
                ranked_idx = np.flatnonzero(valid)[order]
                ranks[ranked_idx] = np.arange(1, len(ranked_idx) + 1, dtype=np.float64)
            rrf_scores += weight / (self.k + ranks)

        # Build exclusion mask from seeds + explicit excludes.
        song_id_to_idx: dict[object, int] = {
            sid: i for i, sid in enumerate(catalog_songs["song_id"])
        }
        exclude_set: set[int] = set()
        for sid in seed_song_ids:
            if sid in song_id_to_idx:
                exclude_set.add(song_id_to_idx[sid])
        if exclude_song_ids:
            for sid in exclude_song_ids:
                if sid in song_id_to_idx:
                    exclude_set.add(song_id_to_idx[sid])

        if exclude_set:
            rrf_scores[np.array(list(exclude_set), dtype=np.int64)] = -np.inf

        candidates = np.flatnonzero(np.isfinite(rrf_scores))
        order = np.argsort(-rrf_scores[candidates], kind="stable")
        top_indices = candidates[order[:top_k]]

        rows = []
        for rank_pos, idx in enumerate(top_indices, start=1):
            sid = int(catalog_songs.iloc[idx]["song_id"])
            row: dict[str, Any] = {
                "rank": rank_pos,
                "song_id": sid,
                "rrf_score": float(rrf_scores[idx]),
            }
            for name, scores in component.items():
                row[f"{name}_score"] = float(scores[idx])
            rows.append(row)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def get_component_scores(
        self,
        user_id: Any,
        item_indices: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return per-engine raw scores for a subset of items.

        Parameters
        ----------
        user_id:
            User identifier forwarded to CF engines.
        item_indices:
            1-D array of item (song) indices to query.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping ``{engine_name: score_array}`` where each array has the
            same length as *item_indices*.

        Raises
        ------
        RuntimeError
            If no engines have been registered.
        """
        if not self._engines:
            raise RuntimeError("No engines registered.")
        all_scores = self._collect_scores(user_id)
        idx = np.asarray(item_indices, dtype=np.int64)
        return {name: scores[idx] for name, scores in all_scores.items()}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _collect_scores(self, user_id: Any) -> dict[str, np.ndarray]:
        """Obtain a score vector from every registered engine.

        Dispatches to ``score_all(user_id)`` for CF / content engines and
        ``score()`` for popularity engines (which have no user-level signal).

        Parameters
        ----------
        user_id:
            Forwarded to engines that accept it.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping from engine name to its full score vector.
        """
        result: dict[str, np.ndarray] = {}
        for name, (engine, _) in self._engines.items():
            try:
                if hasattr(engine, "score_all"):
                    scores = np.asarray(engine.score_all(user_id), dtype=np.float64)
                else:
                    # PopularityEngine.score() returns all scores.
                    scores = np.asarray(engine.score(), dtype=np.float64)
            except Exception as exc:
                # Degrade gracefully: treat engine as unavailable this call.
                import warnings

                warnings.warn(
                    f"Engine '{name}' raised an error during scoring "
                    f"and will be skipped: {exc}",
                    RuntimeWarning,
                    stacklevel=3,
                )
                scores = np.zeros(0, dtype=np.float64)

            result[name] = scores
        return result
