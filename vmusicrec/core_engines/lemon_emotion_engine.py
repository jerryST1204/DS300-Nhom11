"""
LEMON-inspired Emotion-Aware Recommendation Engine.

Architecture:
  - Stage 1 (Emotion Extraction): Pre-computed by emotion_pipeline.py using
    local Ollama (qwen2.5:3b summaries → bge-m3 dense embeddings, 1024-dim).
  - Stage 2 (Emotion Scoring): Cosine similarity between user emotion profile
    and all item emotion embeddings.
  - Stage 3 (Fusion): Weighted blend with TF-IDF content scores.
    final_score(i) = (1 - α) * content_score(i) + α * emotion_score(i)
  - Stage 4 (Diversity): Emotion-aware ranking inherently increases ILD@K
    by pulling in items with different emotional profiles.

Reference: Inspired by LEMON - Lyrics-Emotion Music rEcOmmeNdation framework.
Adapted for Vietnamese catalog using local LLM + multilingual embeddings.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import issparse

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2-D matrix in-place. Rows with zero norm stay zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid divide-by-zero
    return matrix / norms


class LEMONEmotionEngine:
    """
    LEMON-inspired Emotion-Aware Recommendation Engine for Vietnamese music.

    Blends pre-computed dense emotion embeddings (from LLM lyric summaries)
    with TF-IDF content scores using a configurable weighting parameter α.

    Parameters
    ----------
    emotion_weight : float
        α in [0, 1]. 0 = pure content, 1 = pure emotion.
    use_summary_embeddings : bool
        If True, load ``vietnam_song_summary_embeddings.npy`` (pure lyric
        summary vectors). If False, load ``vietnam_song_emotion_embeddings.npy``
        (full title+artist+genre+summary vectors).
    """

    ARCHITECTURE_NOTE = (
        "LEMON-inspired: LLM emotion summaries → multilingual embeddings → weighted score fusion"
    )

    def __init__(
        self,
        emotion_weight: float = 0.5,
        use_summary_embeddings: bool = False,
    ) -> None:
        if not np.isfinite(emotion_weight) or not 0.0 <= emotion_weight <= 1.0:
            raise ValueError("emotion_weight must be a finite float in [0, 1].")
        self.emotion_weight = float(emotion_weight)
        self.use_summary_embeddings = bool(use_summary_embeddings)

        # Populated by load_artifacts()
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.track_ids: list[str] = []
        self.summaries: dict[str, str] = {}
        self._track_id_to_row: dict[str, int] = {}

        # Populated by align_to_catalog()
        self.aligned_embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.has_emotion: np.ndarray = np.empty(0, dtype=bool)
        self.n_songs: int = 0
        self.songs: pd.DataFrame = pd.DataFrame()
        self._song_id_to_aligned_row: dict[int, int] = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_artifacts(self, artifact_dir: str | Path) -> "LEMONEmotionEngine":
        """
        Load emotion embeddings, track IDs, and emotion summaries from disk.

        Parameters
        ----------
        artifact_dir : str | Path
            Directory containing:
            - ``vietnam_song_emotion_embeddings.npy`` (or summary variant)
            - ``song_ids.json``
            - ``emotion_summaries.csv``

        Returns
        -------
        self
        """
        artifact_dir = Path(artifact_dir)

        # --- Choose embedding file ---
        if self.use_summary_embeddings:
            emb_path = artifact_dir / "vietnam_song_summary_embeddings.npy"
            if not emb_path.is_file():
                # graceful fallback
                emb_path = artifact_dir / "vietnam_song_emotion_embeddings.npy"
                logger.warning(
                    "Summary embeddings not found; falling back to full embeddings."
                )
        else:
            emb_path = artifact_dir / "vietnam_song_emotion_embeddings.npy"

        if not emb_path.is_file():
            raise FileNotFoundError(
                f"Emotion embedding file not found: {emb_path}\n"
                "Run emotion_pipeline.py to generate embeddings."
            )

        ids_path = artifact_dir / "song_ids.json"
        if not ids_path.is_file():
            raise FileNotFoundError(f"song_ids.json not found in {artifact_dir}")

        summaries_path = artifact_dir / "emotion_summaries.csv"

        # --- Load embeddings ---
        raw = np.load(emb_path, allow_pickle=False).astype(np.float32)
        if raw.ndim != 2:
            raise ValueError(f"Expected 2-D embedding array, got shape {raw.shape}")

        # --- Load track IDs ---
        with ids_path.open(encoding="utf-8") as fh:
            track_ids = json.load(fh)
        if not isinstance(track_ids, list):
            raise ValueError("song_ids.json must contain a JSON array.")
        track_ids = [str(t) for t in track_ids]
        if len(track_ids) != raw.shape[0]:
            raise ValueError(
                f"Embedding rows ({raw.shape[0]}) != track IDs ({len(track_ids)})."
            )

        # --- L2 normalise ---
        raw = _l2_normalize(raw)

        self.embeddings = raw
        self.track_ids = track_ids
        self._track_id_to_row = {tid: idx for idx, tid in enumerate(track_ids)}

        # --- Load emotion summaries (optional) ---
        self.summaries = {}
        if summaries_path.is_file():
            try:
                df_sum = pd.read_csv(summaries_path, encoding="utf-8")
                for _, row in df_sum.iterrows():
                    tid = str(row.get("track_id", ""))
                    summary = str(row.get("emotion_summary", ""))
                    if tid and summary and summary.lower() not in ("nan", ""):
                        self.summaries[tid] = summary
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load emotion_summaries.csv: %s", exc)

        logger.info(
            "LEMONEmotionEngine loaded %d embeddings (dim=%d), %d summaries.",
            len(self.track_ids),
            self.embeddings.shape[1],
            len(self.summaries),
        )
        return self

    # ------------------------------------------------------------------
    # Catalog alignment
    # ------------------------------------------------------------------

    def align_to_catalog(self, songs: pd.DataFrame) -> "LEMONEmotionEngine":
        """
        Build an aligned embedding matrix for the full song catalog.

        Parameters
        ----------
        songs : pd.DataFrame
            Catalog with at least columns ``song_id`` (int) and ``track_id`` (str).
            Row order determines aligned matrix row indices.

        Returns
        -------
        self
        """
        required = {"song_id", "track_id"}
        missing = required - set(songs.columns)
        if missing:
            raise ValueError(f"songs is missing columns: {missing}")

        songs = songs.reset_index(drop=True).copy()
        n = len(songs)
        dim = self.embeddings.shape[1] if self.embeddings.ndim == 2 else 1024

        aligned = np.zeros((n, dim), dtype=np.float32)
        has_emotion = np.zeros(n, dtype=bool)

        for i, row in enumerate(songs.itertuples(index=False)):
            tid = str(row.track_id)
            emb_row = self._track_id_to_row.get(tid)
            if emb_row is not None:
                aligned[i] = self.embeddings[emb_row]
                has_emotion[i] = True

        self.aligned_embeddings = aligned
        self.has_emotion = has_emotion
        self.n_songs = n
        self.songs = songs
        self._song_id_to_aligned_row = {
            int(row.song_id): i for i, row in enumerate(songs.itertuples(index=False))
        }

        coverage = has_emotion.sum()
        logger.info(
            "Catalog aligned: %d songs, %d (%.1f%%) with emotion embeddings.",
            n,
            coverage,
            100.0 * coverage / max(n, 1),
        )
        return self

    # ------------------------------------------------------------------
    # Core computations
    # ------------------------------------------------------------------

    def build_user_emotion_profile(
        self,
        seed_song_ids: list[int],
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Build a weighted-average emotion profile from seed songs.

        Parameters
        ----------
        seed_song_ids : list[int]
            Catalog song IDs to use as seeds.
        weights : np.ndarray | None
            Per-seed weights. Defaults to uniform.

        Returns
        -------
        np.ndarray
            L2-normalized profile vector of shape (dim,), or zero vector if no
            seeds have emotion embeddings.
        """
        if not seed_song_ids:
            raise ValueError("seed_song_ids must contain at least one song ID.")

        dim = self.aligned_embeddings.shape[1] if self.aligned_embeddings.ndim == 2 else 1024

        rows = []
        row_weights = []
        for idx, sid in enumerate(seed_song_ids):
            aligned_row = self._song_id_to_aligned_row.get(int(sid))
            if aligned_row is None:
                continue
            if not self.has_emotion[aligned_row]:
                continue
            rows.append(aligned_row)
            w = 1.0 if weights is None else float(weights[idx])
            row_weights.append(w)

        if not rows:
            logger.warning(
                "None of the %d seed songs have emotion embeddings. Returning zero profile.",
                len(seed_song_ids),
            )
            return np.zeros(dim, dtype=np.float32)

        w_arr = np.array(row_weights, dtype=np.float32)
        profile = w_arr @ self.aligned_embeddings[rows]
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(dim, dtype=np.float32)
        return (profile / norm).astype(np.float32)

    def emotion_scores(self, profile: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between profile and all aligned embeddings.

        Parameters
        ----------
        profile : np.ndarray
            Shape (dim,). Should be L2-normalized.

        Returns
        -------
        np.ndarray
            Shape (n_songs,). Scores in [0, 1]. Songs without embeddings get 0.
        """
        if profile.ndim != 1:
            raise ValueError("profile must be a 1-D array.")
        raw = self.aligned_embeddings @ profile.astype(np.float32)  # cosine sim ∈ [-1, 1]
        raw = np.clip(raw, -1.0, 1.0)
        normalized = (raw + 1.0) / 2.0  # map to [0, 1]
        # Zero out songs without embeddings (their embedding is all-zeros → sim is 0)
        normalized[~self.has_emotion] = 0.0
        return normalized.astype(np.float32)

    def fuse_scores(
        self,
        content_scores: np.ndarray,
        emotion_scores_arr: np.ndarray,
    ) -> np.ndarray:
        """
        Blend content and emotion scores: (1 - α)*content + α*emotion.

        -inf masking in content_scores is preserved (masked items stay -inf).

        Parameters
        ----------
        content_scores : np.ndarray
            Shape (n_songs,). May contain -inf for excluded items.
        emotion_scores_arr : np.ndarray
            Shape (n_songs,). Values in [0, 1].

        Returns
        -------
        np.ndarray
            Fused scores of shape (n_songs,).
        """
        alpha = self.emotion_weight
        content = np.asarray(content_scores, dtype=np.float64)
        emotion = np.asarray(emotion_scores_arr, dtype=np.float64)
        fused = (1.0 - alpha) * content + alpha * emotion
        # Restore -inf masking from content scores
        fused[~np.isfinite(content)] = -np.inf
        return fused.astype(np.float32)

    # ------------------------------------------------------------------
    # Recommendation interfaces
    # ------------------------------------------------------------------

    def recommend_from_items(
        self,
        seed_song_ids: list[int],
        content_scores: np.ndarray,
        top_k: int = 10,
        exclude_song_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        """
        Return top-k recommendations fusing content and emotion scores.

        Parameters
        ----------
        seed_song_ids : list[int]
            Songs to build the user emotion profile from.
        content_scores : np.ndarray
            Pre-computed content similarity scores, shape (n_songs,).
            Seeds and history should already be masked with -inf by the caller.
        top_k : int
            Number of recommendations to return.
        exclude_song_ids : list[int] | None
            Additional song IDs to exclude from results.

        Returns
        -------
        pd.DataFrame
            Columns: rank, song_id, final_score, content_score,
                     emotion_score, emotion_weight, has_emotion_embedding.
        """
        profile = self.build_user_emotion_profile(seed_song_ids)
        em_scores = self.emotion_scores(profile)
        fused = self.fuse_scores(content_scores, em_scores)

        # Apply seed exclusion
        for sid in seed_song_ids:
            row = self._song_id_to_aligned_row.get(int(sid))
            if row is not None:
                fused[row] = -np.inf

        # Apply additional exclusions
        if exclude_song_ids:
            for sid in exclude_song_ids:
                row = self._song_id_to_aligned_row.get(int(sid))
                if row is not None:
                    fused[row] = -np.inf

        candidates = np.flatnonzero(np.isfinite(fused))
        if len(candidates) == 0:
            return self._empty_result_df()

        top_rows = candidates[np.argsort(-fused[candidates], kind="stable")[:top_k]]

        records = []
        for rank, r in enumerate(top_rows, start=1):
            sid = int(self.songs.iloc[r]["song_id"])
            records.append(
                {
                    "rank": rank,
                    "song_id": sid,
                    "final_score": float(fused[r]),
                    "content_score": float(content_scores[r]),
                    "emotion_score": float(em_scores[r]),
                    "emotion_weight": self.emotion_weight,
                    "has_emotion_embedding": bool(self.has_emotion[r]),
                }
            )
        return pd.DataFrame(records)

    def recommend_for_weights(
        self,
        seed_song_ids: list[int],
        content_scores: np.ndarray,
        emotion_weights: list[float],
        top_k: int = 10,
        exclude_song_ids: list[int] | None = None,
    ) -> dict[float, pd.DataFrame]:
        """
        Compute profile + emotion scores once, return recs for multiple α values.

        Parameters
        ----------
        seed_song_ids : list[int]
        content_scores : np.ndarray
        emotion_weights : list[float]
            Alpha values to evaluate.
        top_k : int
        exclude_song_ids : list[int] | None

        Returns
        -------
        dict[float, pd.DataFrame]
            Keyed by α value.
        """
        profile = self.build_user_emotion_profile(seed_song_ids)
        em_scores = self.emotion_scores(profile)

        # Build exclusion mask
        base_mask = np.zeros(self.n_songs, dtype=bool)
        for sid in seed_song_ids:
            row = self._song_id_to_aligned_row.get(int(sid))
            if row is not None:
                base_mask[row] = True
        if exclude_song_ids:
            for sid in exclude_song_ids:
                row = self._song_id_to_aligned_row.get(int(sid))
                if row is not None:
                    base_mask[row] = True

        results: dict[float, pd.DataFrame] = {}
        for alpha in emotion_weights:
            alpha = float(alpha)
            if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
                raise ValueError(f"Invalid emotion weight: {alpha}")

            content = np.asarray(content_scores, dtype=np.float64)
            emotion = np.asarray(em_scores, dtype=np.float64)
            fused = (1.0 - alpha) * content + alpha * emotion
            fused[~np.isfinite(content)] = -np.inf
            fused[base_mask] = -np.inf

            candidates = np.flatnonzero(np.isfinite(fused))
            if len(candidates) == 0:
                results[alpha] = self._empty_result_df()
                continue

            top_rows = candidates[np.argsort(-fused[candidates], kind="stable")[:top_k]]
            records = []
            for rank, r in enumerate(top_rows, start=1):
                sid = int(self.songs.iloc[r]["song_id"])
                records.append(
                    {
                        "rank": rank,
                        "song_id": sid,
                        "final_score": float(fused[r]),
                        "content_score": float(content_scores[r]),
                        "emotion_score": float(em_scores[r]),
                        "emotion_weight": alpha,
                        "has_emotion_embedding": bool(self.has_emotion[r]),
                    }
                )
            results[alpha] = pd.DataFrame(records)

        return results

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_emotion_summary(self, song_id: int) -> str | None:
        """Return the emotion summary text for a catalog song ID, or None."""
        aligned_row = self._song_id_to_aligned_row.get(int(song_id))
        if aligned_row is None:
            return None
        track_id = str(self.songs.iloc[aligned_row]["track_id"])
        return self.summaries.get(track_id)

    def diversity_gain(
        self,
        baseline_recs: np.ndarray,
        emotion_recs: np.ndarray,
        item_features_tfidf,
    ) -> dict:
        """
        Compute ILD@K for baseline and emotion-augmented recommendation lists.

        Parameters
        ----------
        baseline_recs : np.ndarray
            Ranked array of song IDs (shape: K,) from baseline model.
        emotion_recs : np.ndarray
            Ranked array of song IDs (shape: K,) from emotion model.
        item_features_tfidf :
            TF-IDF feature matrix (sparse or dense) for all catalog songs,
            used to compute intra-list diversity.

        Returns
        -------
        dict
            Keys: baseline_ild, emotion_ild, ild_gain, overlap_rate.
        """
        def _ild(song_ids: np.ndarray) -> float:
            if len(song_ids) < 2:
                return 0.0
            rows = [self._song_id_to_aligned_row.get(int(sid)) for sid in song_ids]
            rows = [r for r in rows if r is not None]
            if len(rows) < 2:
                return 0.0
            if issparse(item_features_tfidf):
                vecs = item_features_tfidf[rows].toarray()
            else:
                vecs = np.asarray(item_features_tfidf)[rows]
            # L2 normalize
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vecs = vecs / norms
            sim_matrix = vecs @ vecs.T
            k = len(rows)
            total_dist = 0.0
            count = 0
            for i in range(k):
                for j in range(i + 1, k):
                    total_dist += 1.0 - float(sim_matrix[i, j])
                    count += 1
            return total_dist / count if count > 0 else 0.0

        baseline_ild = _ild(np.asarray(baseline_recs).ravel())
        emotion_ild = _ild(np.asarray(emotion_recs).ravel())

        k = min(len(baseline_recs), len(emotion_recs))
        b_set = set(int(x) for x in baseline_recs[:k])
        e_set = set(int(x) for x in emotion_recs[:k])
        overlap = len(b_set & e_set) / k if k > 0 else 0.0

        return {
            "baseline_ild": baseline_ild,
            "emotion_ild": emotion_ild,
            "ild_gain": emotion_ild - baseline_ild,
            "overlap_rate": overlap,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _empty_result_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "rank",
                "song_id",
                "final_score",
                "content_score",
                "emotion_score",
                "emotion_weight",
                "has_emotion_embedding",
            ]
        )

    def __repr__(self) -> str:
        return (
            f"LEMONEmotionEngine("
            f"emotion_weight={self.emotion_weight}, "
            f"use_summary_embeddings={self.use_summary_embeddings}, "
            f"n_songs={self.n_songs}, "
            f"n_embeddings={len(self.track_ids)})"
        )
