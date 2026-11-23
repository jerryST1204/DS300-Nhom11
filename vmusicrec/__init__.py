"""
vmusicrec — Vietnamese Music Recommendation Package
====================================================

A production-quality recommendation system for Vietnamese music (V-MusicRec).

Exposes the main pipeline classes:

* :class:`~vmusicrec.data_pipeline.preprocessing.CatalogPreprocessor`
* :class:`~vmusicrec.data_pipeline.feature_extractor.FeatureExtractor`
* :class:`~vmusicrec.core_engines.popularity_engine.PopularityEngine`
* :class:`~vmusicrec.core_engines.content_engine.ContentEngine`
* :class:`~vmusicrec.core_engines.item_cf_engine.ItemCFEngine`
* :class:`~vmusicrec.core_engines.funk_svd_engine.FunkSVDEngine`
* :class:`~vmusicrec.core_engines.hybrid_rrf_engine.HybridRRFEngine`
* :class:`~vmusicrec.core_engines.lemon_emotion_engine.LEMONEmotionEngine`
* :class:`~vmusicrec.evaluation.metrics.RecommendationMetrics`
* :class:`~vmusicrec.evaluation.diversity.DiversityEvaluator`
* :class:`~vmusicrec.cli_backend.VMusicRecCLI`
"""

from typing import TYPE_CHECKING

from vmusicrec.core_engines.content_engine import ContentEngine
from vmusicrec.core_engines.funk_svd_engine import FunkSVDEngine
from vmusicrec.core_engines.hybrid_rrf_engine import HybridRRFEngine
from vmusicrec.core_engines.item_cf_engine import ItemCFEngine
from vmusicrec.core_engines.lemon_emotion_engine import LEMONEmotionEngine
from vmusicrec.core_engines.popularity_engine import PopularityEngine
from vmusicrec.data_pipeline.feature_extractor import FeatureExtractor
from vmusicrec.data_pipeline.preprocessing import CatalogPreprocessor
from vmusicrec.evaluation.diversity import DiversityEvaluator
from vmusicrec.evaluation.metrics import RecommendationMetrics

if TYPE_CHECKING:
    from vmusicrec.cli_backend import VMusicRecCLI

__all__ = [
    "CatalogPreprocessor",
    "ContentEngine",
    "DiversityEvaluator",
    "FeatureExtractor",
    "FunkSVDEngine",
    "HybridRRFEngine",
    "ItemCFEngine",
    "LEMONEmotionEngine",
    "PopularityEngine",
    "RecommendationMetrics",
    "VMusicRecCLI",
]

__version__ = "0.1.0"


def __getattr__(name: str) -> object:
    if name == "VMusicRecCLI":
        from vmusicrec.cli_backend import VMusicRecCLI

        return VMusicRecCLI
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
