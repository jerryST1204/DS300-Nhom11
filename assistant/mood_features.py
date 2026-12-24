"""Read the frozen exploratory Mood predictions for the audio/lyrics intersection."""
import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "reports/audio_mood_experiments/audit/mood_selected.json"
KEYS = {"sad", "happy", "chill", "energetic", "nostalgic", "romantic", "tense", "solemn"}
ALIASES = {"chill": "relaxing"}


@lru_cache(maxsize=1)
def predictions():
    if not PATH.exists():
        return {}
    data = json.loads(PATH.read_text(encoding="utf8"))
    if any(len(v) != 2 or len(set(v)) != 2 or set(v) - set(KEYS) for v in data.values()):
        raise ValueError("Invalid Mood predictions")
    return {t: tuple(ALIASES.get(k, k) for k in v) for t,v in data.items()}
