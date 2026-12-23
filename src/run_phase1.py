"""End-to-end Phase 1 pipeline runner for the Duolingo Forgetting Curve project."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from src.data_loader import load_or_sample_data
from src.eda import generate_all_eda_charts, print_eda_summary
from src.features import engineer_features
from src.modeling import train_and_evaluate_models
from src.predict import predict_recall


def main() -> None:
    print("\n[Step 1/5] Loading / sampling 500,000 rows from Duolingo dataset...")
    raw_df = load_or_sample_data()

    print("\n[Step 2/5] Engineering leak-free forgetting-curve features...")
    df = engineer_features(raw_df)

    print("\n[Step 3/5] Running Exploratory Data Analysis & generating 3 charts...")
    print_eda_summary(df)
    chart_paths = generate_all_eda_charts(df, show=False)
    for path in chart_paths:
        print(f"  Saved chart: {path}")

    print("\n[Step 4/5] Training & evaluating models (GroupShuffleSplit by user_id)...")
    train_and_evaluate_models(df, verbose=True)

    print("\n[Step 5/5] Verifying Phase 2 inference helper `predict_recall`...")
    test_cases = [
        (0.1, 20, 20),
        (1.0, 10, 9),
        (14.0, 10, 9),
        (30.0, 10, 3),
        (7.0, 1, 0),
    ]
    for d, seen, corr in test_cases:
        prob = predict_recall(d, seen, corr)
        print(f"  predict_recall(delta_days={d:>4}, history_seen={seen:>2}, history_correct={corr:>2}) -> {prob:.4f}")

    print("\nPhase 1 pipeline completed successfully!")


if __name__ == "__main__":
    main()
