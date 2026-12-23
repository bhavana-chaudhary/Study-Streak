"""Phase 2 inference helper: predict word recall probability cleanly."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib

from src.config import BEST_MODEL_PATH
from src.features import build_feature_row


@lru_cache(maxsize=2)
def _load_model_bundle(model_path: str = str(BEST_MODEL_PATH)) -> Dict[str, Any]:
    """Load and cache the saved forgetting model artifact from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run `python -m src.run_phase1` first."
        )
    return joblib.load(path)


def predict_recall(
    delta_days: float,
    history_seen: int,
    history_correct: int,
    model_path: Path = BEST_MODEL_PATH,
) -> float:
    """Predict the probability (0.0 to 1.0) that a learner recalls a word.

    Args:
        delta_days: Days elapsed since the learner last practiced this word (>= 0).
        history_seen: Total times the learner has seen this word before (>= 0).
        history_correct: Total times the learner recalled it correctly before
            (clamped to [0, history_seen]).
        model_path: Optional override path to the serialized `.pkl` model file.

    Returns:
        Predicted recall probability as a Python float in [0.0, 1.0].

    Example:
        >>> predict_recall(delta_days=1.0, history_seen=10, history_correct=9)
        0.91...
    """
    if delta_days < 0:
        raise ValueError(f"delta_days must be non-negative, got {delta_days}")
    if history_seen < 0 or history_correct < 0:
        raise ValueError("history_seen and history_correct must be non-negative.")

    bundle = _load_model_bundle(str(model_path))
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    X_row = build_feature_row(
        delta_days=delta_days,
        history_seen=history_seen,
        history_correct=history_correct,
    )[feature_cols]

    prediction = float(model.predict(X_row)[0])
    return float(min(max(prediction, 0.0), 1.0))


if __name__ == "__main__":
    scenarios = [
        ("Freshly practiced strong word (0.1 days, 15/15)", 0.1, 15, 15),
        ("Practiced 1 day ago (1 day, 10/9)", 1.0, 10, 9),
        ("Practiced 14 days ago (14 days, 10/9)", 14.0, 10, 9),
        ("Hard word after 30 days (30 days, 10/3)", 30.0, 10, 3),
        ("Brand-new word after 7 days (7 days, 1/0)", 7.0, 1, 0),
    ]
    print("Sample Phase 2 Predictions (`predict_recall`):")
    for label, d, seen, corr in scenarios:
        prob = predict_recall(d, seen, corr)
        print(f"  - {label:<46} -> {prob:.4f} ({prob*100:.1f}%)")
