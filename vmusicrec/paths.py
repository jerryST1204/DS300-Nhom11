"""Paths to package-local datasets and prebuilt model artifacts."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PACKAGE_ROOT / "data"
TRAINED_ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts" / "trained"
EMOTION_ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts" / "emotion"
