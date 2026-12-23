"""Memory-safe random sampling and Parquet caching for Duolingo's 13M dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    CSV_CHUNK_SIZE,
    FALLBACK_RAW_CSV_PATH,
    RANDOM_SEED,
    RAW_CSV_PATH,
    SAMPLE_PARQUET_PATH,
    SAMPLE_SIZE,
)


def resolve_raw_csv_path(csv_path: Optional[Path] = None) -> Path:
    """Resolve the path to learning_traces.13m.csv with a root fallback."""
    if csv_path is not None:
        path = Path(csv_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Raw dataset not found at: {path}")

    if RAW_CSV_PATH.exists():
        return RAW_CSV_PATH
    if FALLBACK_RAW_CSV_PATH.exists():
        return FALLBACK_RAW_CSV_PATH
    raise FileNotFoundError(
        f"Raw dataset not found at {RAW_CSV_PATH} or {FALLBACK_RAW_CSV_PATH}."
    )


def count_csv_rows(csv_path: Path) -> int:
    """Count data rows (excluding header) quickly in constant memory."""
    newline_count = 0
    with csv_path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            newline_count += chunk.count(b"\n")
    # Subtract 1 for the header row
    return max(newline_count - 1, 0)


def load_or_sample_data(
    sample_size: int = SAMPLE_SIZE,
    random_seed: int = RANDOM_SEED,
    raw_csv_path: Optional[Path] = None,
    parquet_path: Path = SAMPLE_PARQUET_PATH,
    force_resample: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load cached 500k Parquet sample, or create it via memory-safe streaming.

    To avoid loading all 12.85M rows (~1.3 GB CSV) into RAM at once:
    1. Count total rows in a fast binary scan.
    2. Draw exact uniformly random row indices with a fixed NumPy Generator seed.
    3. Stream the CSV in chunks and retain only rows selected by the boolean mask.
    4. Save the sampled DataFrame to Parquet so future runs load in <1 second.
    """
    parquet_path = Path(parquet_path)

    if parquet_path.exists() and not force_resample:
        if verbose:
            print(f"Loading cached sample from {parquet_path}...")
        df = pd.read_parquet(parquet_path)
        if verbose:
            print(f"Loaded {len(df):,} rows and {df.shape[1]} columns from Parquet.")
        return df

    csv_path = resolve_raw_csv_path(raw_csv_path)
    if verbose:
        print(f"Counting rows in {csv_path}...")
    total_rows = count_csv_rows(csv_path)
    if verbose:
        print(f"Found {total_rows:,} data rows. Drawing {sample_size:,} random rows (seed={random_seed})...")

    if sample_size >= total_rows:
        df = pd.read_csv(csv_path)
    else:
        rng = np.random.default_rng(random_seed)
        selected_indices = rng.choice(total_rows, size=sample_size, replace=False)
        mask = np.zeros(total_rows, dtype=bool)
        mask[selected_indices] = True

        sampled_chunks: list[pd.DataFrame] = []
        row_offset = 0

        dtypes = {
            "p_recall": "float32",
            "timestamp": "int64",
            "delta": "int64",
            "user_id": "string",
            "learning_language": "string",
            "ui_language": "string",
            "lexeme_id": "string",
            "lexeme_string": "string",
            "history_seen": "int32",
            "history_correct": "int32",
            "session_seen": "int32",
            "session_correct": "int32",
        }

        for chunk in pd.read_csv(csv_path, chunksize=CSV_CHUNK_SIZE, dtype=dtypes):
            chunk_len = len(chunk)
            chunk_mask = mask[row_offset : row_offset + chunk_len]
            if chunk_mask.any():
                sampled_chunks.append(chunk.loc[chunk_mask])
            row_offset += chunk_len

        df = pd.concat(sampled_chunks, ignore_index=True)

    # Shuffle the sampled rows reproducibly
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    if verbose:
        size_mb = parquet_path.stat().st_size / (1024 * 1024)
        print(f"Saved {len(df):,} sampled rows to {parquet_path} ({size_mb:.1f} MB).")

    return df
