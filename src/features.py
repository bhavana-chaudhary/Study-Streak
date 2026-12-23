"""Leak-free feature engineering for Duolingo's Forgetting Curve dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLS

SECONDS_PER_DAY = 86_400.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free forgetting-curve features from raw learning traces.

    All model features depend ONLY on information known *before* the practice
    session starts (`delta`, `history_seen`, `history_correct`). Columns from
    the current session (`session_seen`, `session_correct`) are strictly
    excluded from features because `p_recall = session_correct / session_seen`.
    """
    out = df.copy()

    # 1. Convert elapsed time from seconds to non-negative days
    delta_seconds = pd.to_numeric(out["delta"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["delta_days"] = delta_seconds / SECONDS_PER_DAY

    # 2. Log-transformed delay (compresses extreme multi-month gaps cleanly)
    out["log_delta_days"] = np.log1p(out["delta_days"])

    # 3. Clean practice history counts
    history_seen = pd.to_numeric(out["history_seen"], errors="coerce").fillna(0.0).clip(lower=0.0)
    history_correct = pd.to_numeric(out["history_correct"], errors="coerce").fillna(0.0).clip(lower=0.0)
    # Guard against noisy records where history_correct slightly exceeds history_seen
    history_correct = np.minimum(history_correct, history_seen)

    out["history_seen"] = history_seen.astype("float64")
    out["history_correct"] = history_correct.astype("float64")
    out["history_wrong"] = np.maximum(out["history_seen"] - out["history_correct"], 0.0)

    # 4. Safe prior accuracy (avoid division by zero when history_seen == 0)
    out["history_accuracy"] = np.where(
        out["history_seen"] > 0,
        out["history_correct"] / np.where(out["history_seen"] > 0, out["history_seen"], 1.0),
        0.0,
    )
    out["history_accuracy"] = np.clip(out["history_accuracy"], 0.0, 1.0)

    # 5. Log-scaled practice counts (diminishing returns of repetition)
    out["log_history_seen"] = np.log1p(out["history_seen"])
    out["log_history_correct"] = np.log1p(out["history_correct"])
    out["log_history_wrong"] = np.log1p(out["history_wrong"])

    # 6. Decay pressure interaction: long time gap hurts less after many repetitions
    out["decay_pressure"] = out["log_delta_days"] / (1.0 + out["log_history_seen"])

    # 7. Guarantee zero infinities or NaNs across every engineered feature
    for col in FEATURE_COLS:
        out[col] = (
            pd.to_numeric(out[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float64")
        )

    return out


def build_feature_row(
    delta_days: float,
    history_seen: int | float,
    history_correct: int | float,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame matching the training schema.

    Used by `src/predict.py` so Phase 2 inference applies the exact same
    transformations and edge-case safeguards as Phase 1 training.
    """
    delta_days_clean = max(float(delta_days), 0.0)
    seen_clean = max(float(history_seen), 0.0)
    correct_clean = min(max(float(history_correct), 0.0), seen_clean)

    raw_row = pd.DataFrame(
        {
            "delta": [delta_days_clean * SECONDS_PER_DAY],
            "history_seen": [seen_clean],
            "history_correct": [correct_clean],
        }
    )
    engineered = engineer_features(raw_row)
    return engineered[FEATURE_COLS]
