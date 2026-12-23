"""Central configuration, file paths, and schema metadata for Phase 1."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHARTS_DIR = PROJECT_ROOT / "charts"
MODELS_DIR = PROJECT_ROOT / "models"

# Data paths
RAW_CSV_PATH = DATA_DIR / "learning_traces.13m.csv"
FALLBACK_RAW_CSV_PATH = PROJECT_ROOT / "learning_traces.13m.csv"
SAMPLE_PARQUET_PATH = DATA_DIR / "sample_500k.parquet"

# Output paths
BEST_MODEL_PATH = MODELS_DIR / "forgetting_model.pkl"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
STUDY_DB_PATH = DATA_DIR / "study_app.db"

# Reproducibility & sampling settings
RANDOM_SEED = 42
SAMPLE_SIZE = 500_000
CSV_CHUNK_SIZE = 250_000
TEST_SIZE = 0.20

# Target & grouping columns
TARGET_COL = "p_recall"
GROUP_COL = "user_id"

# Engineered model feature columns (all derived strictly from delta_days, history_seen, history_correct)
FEATURE_COLS = [
    "delta_days",
    "log_delta_days",
    "history_seen",
    "history_correct",
    "history_wrong",
    "history_accuracy",
    "log_history_seen",
    "log_history_correct",
    "log_history_wrong",
    "decay_pressure",
]

# Human-readable descriptions for every raw column in Duolingo's HLR dataset
COLUMN_DESCRIPTIONS = {
    "p_recall": "Proportion of exercises in this session where the learner recalled the word (session_correct / session_seen).",
    "timestamp": "Unix timestamp (seconds since 1970-01-01 UTC) when the practice session took place.",
    "delta": "Time elapsed (in seconds) since the learner last practiced this specific word.",
    "user_id": "Anonymized unique identifier for each Duolingo learner.",
    "learning_language": "ISO language code of the language being learned (e.g., es, fr, de, en).",
    "ui_language": "ISO language code of the learner's app interface language.",
    "lexeme_id": "Unique hash identifier for the specific word/lexeme being practiced.",
    "lexeme_string": "Surface word form, lemma, and grammatical tags (e.g., lernt/lernen<vblex><pri><p3><sg>).",
    "history_seen": "Total number of times the learner had seen this word BEFORE this session.",
    "history_correct": "Total number of times the learner answered this word correctly BEFORE this session.",
    "session_seen": "Number of times the word appeared DURING this current session (do not use as feature - target leakage!).",
    "session_correct": "Number of times the learner answered correctly DURING this session (do not use as feature - target leakage!).",
}
