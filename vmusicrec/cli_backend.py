"""
V-MusicRec CLI Backend
======================

Exposes three recommendation modes:

  popular  – Catalog popularity ranking (view + like count weighted score).
  liked    – Content-based recommendations seeded by liked track IDs.
  emotion  – LEMON-inspired emotion-aware recommendations (content + emotion blend).

Usage
-----
    python -m vmusicrec.cli_backend popular [--top-k K] [--catalog PATH]
    python -m vmusicrec.cli_backend liked   --track-id ID [--track-id ID ...] [--top-k K] [--emotion-weight W]
    python -m vmusicrec.cli_backend emotion --track-id ID [--track-id ID ...] [--top-k K] [--emotion-weight W]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from vmusicrec.core_engines.lemon_emotion_engine import LEMONEmotionEngine
from vmusicrec.model_bundle import TrainedModelBundle
from vmusicrec.paths import EMOTION_ARTIFACTS_DIR, TRAINED_ARTIFACTS_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CLI Backend class
# ---------------------------------------------------------------------------


class VMusicRecCLI:
    """
    High-level CLI backend for the V-MusicRec recommendation system.

    Loads the ``TrainedModelBundle`` from ``artifacts/trained`` and optionally
    attaches a ``LEMONEmotionEngine`` for emotion-aware recommendations.

    Parameters
    ----------
    artifacts_dir : str | Path | None
        Path to the ``artifacts/trained`` directory. Defaults to
        the project's configured trained-artifacts directory.
    catalog_path : str | Path | None
        Not used directly (catalog is loaded from the bundle); reserved for
        future use or standalone catalog overrides.
    """

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        catalog_path: str | Path | None = None,
    ) -> None:
        # Resolve default artifacts directory
        if artifacts_dir is None:
            artifacts_dir = TRAINED_ARTIFACTS_DIR

        self.artifacts_dir = Path(artifacts_dir)
        self.catalog_path = Path(catalog_path) if catalog_path else None

        try:
            self.bundle: TrainedModelBundle = TrainedModelBundle(self.artifacts_dir)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Trained artifacts not found at: {self.artifacts_dir}\n"
                "Run `python -m vmusicrec.training.train_model_artifacts` first.\n"
                f"Original error: {exc}"
            ) from exc

        self._emotion_engine: "LEMONEmotionEngine | None" = None

    # ------------------------------------------------------------------
    # Emotion engine (lazy load)
    # ------------------------------------------------------------------

    def _ensure_emotion_engine(self, emotion_weight: float) -> "LEMONEmotionEngine":
        """Load and align the LEMON engine on first use."""
        emotion_artifacts = (
            EMOTION_ARTIFACTS_DIR
            if self.artifacts_dir == TRAINED_ARTIFACTS_DIR
            else self.artifacts_dir.parent / "emotion"
        )
        if not emotion_artifacts.is_dir():
            raise FileNotFoundError(
                f"Emotion artifacts directory not found: {emotion_artifacts}\n"
                "Run `python -m vmusicrec.emotion.pipeline` to generate embeddings."
            )

        # Re-create if weight changed
        if self._emotion_engine is None or self._emotion_engine.emotion_weight != emotion_weight:
            engine = LEMONEmotionEngine(emotion_weight=emotion_weight)
            engine.load_artifacts(emotion_artifacts)
            # Align to the catalog loaded by the bundle
            catalog = self.bundle.catalog.reset_index(drop=True)
            if "track_id" not in catalog.columns or "song_id" not in catalog.columns:
                raise ValueError("Catalog must contain 'track_id' and 'song_id' columns.")
            engine.align_to_catalog(catalog[["song_id", "track_id"]])
            self._emotion_engine = engine

        return self._emotion_engine

    # ------------------------------------------------------------------
    # Public recommendation methods
    # ------------------------------------------------------------------

    def run_popular(
        self,
        top_k: int = 10,
        exclude_track_ids: list[str] | None = None,
    ) -> list[dict]:
        """
        Return the most popular catalog tracks.

        Parameters
        ----------
        top_k : int
        exclude_track_ids : list[str] | None

        Returns
        -------
        list[dict]
            Each dict has keys: rank, track_id, title, artist, score, [genre, …].
        """
        results = self.bundle.recommend_popular(
            top_k=top_k,
            exclude_track_ids=exclude_track_ids or [],
        )
        return self._add_ranks(results)

    def run_liked(
        self,
        track_ids: list[str],
        top_k: int = 10,
        emotion_weight: float = 0.0,
    ) -> list[dict]:
        """
        Content-based recommendations seeded by liked track IDs.

        If ``emotion_weight > 0``, blends content scores with LEMON emotion scores.

        Parameters
        ----------
        track_ids : list[str]
        top_k : int
        emotion_weight : float
            α in [0, 1]. 0 = pure content.

        Returns
        -------
        list[dict]
        """
        if not track_ids:
            raise ValueError("At least one track_id is required.")
        if emotion_weight > 0:
            return self.run_emotion_aware(
                track_ids=track_ids,
                top_k=top_k,
                emotion_weight=emotion_weight,
            )
        results = self.bundle.recommend_similar(track_ids=track_ids, top_k=top_k)
        return self._add_ranks(results)

    def run_emotion_aware(
        self,
        track_ids: list[str],
        top_k: int = 10,
        emotion_weight: float = 0.5,
    ) -> list[dict]:
        """
        LEMON emotion-aware recommendations.

        Blends TF-IDF content scores with LLM-derived emotion embedding scores.

        Parameters
        ----------
        track_ids : list[str]
        top_k : int
        emotion_weight : float
            α in [0, 1]. 0 = pure content, 1 = pure emotion.

        Returns
        -------
        list[dict]
        """
        if not track_ids:
            raise ValueError("At least one track_id is required.")
        results = self.bundle.recommend_emotion_aware(
            track_ids=track_ids,
            top_k=top_k,
            emotion_weight=emotion_weight,
        )
        return self._add_ranks(results)

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def format_results(
        self,
        results: list[dict],
        mode: str,
        show_scores: bool = True,
    ) -> str:
        """
        Format recommendation results as a human-readable table string.

        Parameters
        ----------
        results : list[dict]
        mode : str
            One of "popular", "liked", "emotion".
        show_scores : bool
            Whether to include numeric score columns.

        Returns
        -------
        str
        """
        mode_labels = {
            "popular": "🎵 Popular Tracks",
            "liked": "🎵 Recommended (Content-Based)",
            "emotion": "🎵 Emotion-Aware Recommendations (LEMON)",
        }
        header = mode_labels.get(mode, f"🎵 Recommendations [{mode}]")

        if not results:
            return f"{header}\n  (no results)\n"

        lines = [
            "",
            f"  {header}",
            f"  {'─' * 70}",
        ]

        # Determine columns to show
        score_key = "score"
        for item in results:
            if "final_score" in item:
                score_key = "final_score"
                break

        for item in results:
            rank = item.get("rank", "?")
            title = str(item.get("title", "Unknown"))[:35]
            artist = str(item.get("artist", ""))[:25]
            genre = str(item.get("genre", ""))[:15]
            tid = str(item.get("track_id", ""))

            line = f"  {rank:>3}. {title:<36} {artist:<26}"
            if genre and genre.lower() not in ("nan", ""):
                line += f" [{genre}]"
            if show_scores and score_key in item:
                line += f"  score={item[score_key]:.4f}"
            if mode == "emotion" and "emotion_score" in item:
                line += f"  em={item.get('emotion_score', 0):.3f}"
            line += f"  ({tid})"
            lines.append(line)

        lines.append(f"  {'─' * 70}")
        lines.append(f"  {len(results)} result(s) | mode={mode}")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _add_ranks(results: list[dict]) -> list[dict]:
        """Add a 1-based 'rank' field to each result dict."""
        for i, item in enumerate(results, start=1):
            item.setdefault("rank", i)
        return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vmusicrec",
        description="V-MusicRec – Vietnamese Music Recommendation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  vmusicrec popular --top-k 10\n"
            "  vmusicrec liked --track-id VN001 --track-id VN002 --top-k 5\n"
            "  vmusicrec emotion --track-id VN001 --emotion-weight 0.4\n"
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Path to artifacts/trained directory. Defaults to auto-detected location.",
    )
    parser.add_argument(
        "--no-scores",
        action="store_true",
        help="Suppress numeric score columns in output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # --- popular ---
    pop = sub.add_parser("popular", help="Rank catalog tracks by popularity.")
    pop.add_argument("--top-k", type=int, default=10, help="Number of results (default 10).")
    pop.add_argument(
        "--exclude-track-id",
        dest="exclude_track_ids",
        action="append",
        default=None,
        metavar="ID",
        help="Track IDs to exclude. Repeatable.",
    )

    # --- liked ---
    liked = sub.add_parser(
        "liked",
        help="Content-based recs from liked track IDs. Add --emotion-weight to blend emotion.",
    )
    liked.add_argument(
        "--track-id",
        dest="track_ids",
        action="append",
        required=True,
        metavar="ID",
        help="Liked track ID. Repeatable.",
    )
    liked.add_argument("--top-k", type=int, default=10, help="Number of results (default 10).")
    liked.add_argument(
        "--emotion-weight",
        type=float,
        default=0.0,
        help="Emotion blend weight α ∈ [0, 1] (default 0 = pure content).",
    )

    # --- emotion ---
    emo = sub.add_parser(
        "emotion",
        help="LEMON emotion-aware recs (content + LLM emotion embedding blend).",
    )
    emo.add_argument(
        "--track-id",
        dest="track_ids",
        action="append",
        required=True,
        metavar="ID",
        help="Seed track ID. Repeatable.",
    )
    emo.add_argument("--top-k", type=int, default=10, help="Number of results (default 10).")
    emo.add_argument(
        "--emotion-weight",
        type=float,
        default=0.5,
        help="Emotion blend weight α ∈ [0, 1] (default 0.5).",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(
        level=logging.WARNING,
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    parser = _build_parser()
    args = parser.parse_args(argv)

    # --- Initialise CLI backend ---
    try:
        cli = VMusicRecCLI(artifacts_dir=args.artifacts_dir)
    except FileNotFoundError as exc:
        print(f"\n❌ Setup error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ImportError as exc:
        print(f"\n❌ Import error: {exc}", file=sys.stderr)
        sys.exit(1)

    show_scores = not args.no_scores

    # --- Dispatch ---
    try:
        if args.command == "popular":
            results = cli.run_popular(
                top_k=args.top_k,
                exclude_track_ids=args.exclude_track_ids,
            )
            print(cli.format_results(results, mode="popular", show_scores=show_scores))

        elif args.command == "liked":
            results = cli.run_liked(
                track_ids=args.track_ids,
                top_k=args.top_k,
                emotion_weight=args.emotion_weight,
            )
            mode = "emotion" if args.emotion_weight > 0 else "liked"
            print(cli.format_results(results, mode=mode, show_scores=show_scores))

        elif args.command == "emotion":
            results = cli.run_emotion_aware(
                track_ids=args.track_ids,
                top_k=args.top_k,
                emotion_weight=args.emotion_weight,
            )
            print(cli.format_results(results, mode="emotion", show_scores=show_scores))

        else:
            parser.print_help()
            sys.exit(1)

    except ValueError as exc:
        print(f"\n❌ Input error: {exc}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as exc:
        print(f"\n❌ Missing file: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"\n❌ Unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        logger.exception("Unexpected error in CLI")
        sys.exit(1)


if __name__ == "__main__":
    main()
