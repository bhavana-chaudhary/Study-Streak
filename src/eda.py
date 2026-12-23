"""Exploratory Data Analysis (EDA) summaries and chart generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CHARTS_DIR, COLUMN_DESCRIPTIONS


def print_eda_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Print dataset shape, column descriptions, missing values, and statistics."""
    print("=" * 72)
    print("EXPLORATORY DATA ANALYSIS (EDA) SUMMARY")
    print("=" * 72)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Unique learners (user_id): {df['user_id'].nunique():,}")
    print(f"Unique words (lexeme_id):  {df['lexeme_id'].nunique():,}")
    print(f"Learning languages:        {df['learning_language'].nunique()} ({', '.join(sorted(df['learning_language'].dropna().unique()))})")
    print()

    print("Column Descriptions:")
    for col in df.columns:
        desc = COLUMN_DESCRIPTIONS.get(col, "Engineered feature.")
        print(f"  - {col:<18} ({str(df[col].dtype):<8}): {desc}")
    print()

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(3)
    missing_table = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    print("Missing Values:")
    print(missing_table.to_string())
    print()

    numeric_cols = [
        c
        for c in ["p_recall", "delta", "delta_days", "history_seen", "history_correct", "history_accuracy", "session_seen", "session_correct"]
        if c in df.columns
    ]
    print("Basic Summary Statistics (Key Numeric Columns):")
    stats = df[numeric_cols].describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T
    print(stats.round(4).to_string())
    print()

    pct_perfect = (df["p_recall"] == 1.0).mean() * 100
    pct_zero = (df["p_recall"] == 0.0).mean() * 100
    mean_recall = df["p_recall"].mean()
    print(f"Target Highlights (`p_recall`):")
    print(f"  - Mean p_recall:           {mean_recall:.4f}")
    print(f"  - Exact 1.0 (perfect):     {pct_perfect:.2f}%")
    print(f"  - Exact 0.0 (complete miss): {pct_zero:.2f}%")
    print(f"  - Partial (0 < p < 1):     {100.0 - pct_perfect - pct_zero:.2f}%")
    print("=" * 72)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_users": int(df["user_id"].nunique()),
        "n_lexemes": int(df["lexeme_id"].nunique()),
        "mean_p_recall": float(mean_recall),
        "pct_perfect_recall": float(pct_perfect),
        "pct_zero_recall": float(pct_zero),
        "total_missing": int(missing.sum()),
    }


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )


def plot_p_recall_distribution(
    df: pd.DataFrame,
    save_path: Path = CHARTS_DIR / "01_p_recall_distribution.png",
    show: bool = False,
) -> Path:
    """Chart 1: Distribution of recall probability (`p_recall`)."""
    _configure_plot_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Left panel: Histogram of p_recall
    ax1 = axes[0]
    sns.histplot(df["p_recall"], bins=20, color="#2563EB", edgecolor="white", alpha=0.9, ax=ax1)
    mean_val = df["p_recall"].mean()
    ax1.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=2, label=f"Mean = {mean_val:.3f}")
    ax1.set_title("Distribution of Recall Probability (p_recall)")
    ax1.set_xlabel("Recall Probability (p_recall = session_correct / session_seen)")
    ax1.set_ylabel("Number of Learning Traces")
    ax1.legend(loc="upper left", frameon=True)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    # Right panel: Breakdown of Perfect vs Partial vs Zero recall
    ax2 = axes[1]
    categories = pd.Series(
        np.where(
            df["p_recall"] == 1.0,
            "Perfect Recall\n(p = 1.0)",
            np.where(df["p_recall"] == 0.0, "Complete Miss\n(p = 0.0)", "Partial Recall\n(0 < p < 1)"),
        )
    )
    order = ["Perfect Recall\n(p = 1.0)", "Partial Recall\n(0 < p < 1)", "Complete Miss\n(p = 0.0)"]
    pcts = (categories.value_counts(normalize=True).reindex(order) * 100).fillna(0.0)
    palette = ["#16A34A", "#F59E0B", "#DC2626"]
    bars = ax2.bar(order, pcts.values, color=palette, edgecolor="white", width=0.58)
    for bar, pct in zip(bars, pcts.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
        )
    ax2.set_ylim(0, 100)
    ax2.set_title("Recall Outcome Breakdown")
    ax2.set_ylabel("Percentage of Sessions (%)")
    ax2.set_xlabel("Session Outcome")

    fig.suptitle("Duolingo Recall Probability Distribution (500,000 Learning Traces)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_forgetting_curve(
    df: pd.DataFrame,
    save_path: Path = CHARTS_DIR / "02_forgetting_curve_delta.png",
    show: bool = False,
) -> Path:
    """Chart 2: Forgetting curve — recall probability vs time since last practice."""
    _configure_plot_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    delta_days = df["delta_days"] if "delta_days" in df.columns else df["delta"] / 86_400.0
    bins = [-0.001, 1 / 24, 6 / 24, 1.0, 3.0, 7.0, 14.0, 30.0, 90.0, 180.0, np.inf]
    labels = [
        "< 1 hr",
        "1–6 hrs",
        "6–24 hrs",
        "1–3 days",
        "3–7 days",
        "1–2 wks",
        "2–4 wks",
        "1–3 mos",
        "3–6 mos",
        "6+ mos",
    ]
    tmp = pd.DataFrame({"p_recall": df["p_recall"].values, "time_bin": pd.cut(delta_days, bins=bins, labels=labels)})
    summary = (
        tmp.groupby("time_bin", observed=True)["p_recall"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"].clip(lower=1))

    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(summary))

    # Secondary translucent bars for sample counts
    ax2 = ax1.twinx()
    ax2.bar(x, summary["count"], color="#CBD5E1", alpha=0.45, width=0.55, label="Sample Count")
    ax2.set_ylabel("Number of Observations", color="#64748B")
    ax2.tick_params(axis="y", labelcolor="#64748B")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.grid(False)

    # Primary forgetting curve line with 95% confidence band
    ax1.plot(x, summary["mean"], color="#1D4ED8", marker="o", linewidth=2.6, markersize=7, label="Mean Recall Probability")
    ax1.fill_between(
        x,
        summary["mean"] - summary["ci95"],
        summary["mean"] + summary["ci95"],
        color="#3B82F6",
        alpha=0.22,
        label="95% Confidence Interval",
    )

    for xi, mean_y in zip(x, summary["mean"]):
        ax1.annotate(
            f"{mean_y:.3f}",
            (xi, mean_y),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(summary["time_bin"], rotation=25, ha="right")
    ax1.set_xlabel("Time Elapsed Since Last Practice (delta)")
    ax1.set_ylabel("Mean Recall Probability (p_recall)", color="#1D4ED8")
    ax1.tick_params(axis="y", labelcolor="#1D4ED8")
    y_min = max(0.0, summary["mean"].min() - 0.05)
    y_max = min(1.0, summary["mean"].max() + 0.04)
    ax1.set_ylim(y_min, y_max)
    ax1.set_title("The Ebbinghaus Forgetting Curve: Recall Drops as Time Since Last Practice Increases")

    # Combine legends cleanly in open upper-right space
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_practice_history_vs_recall(
    df: pd.DataFrame,
    save_path: Path = CHARTS_DIR / "03_practice_history_vs_recall.png",
    show: bool = False,
) -> Path:
    """Chart 3: Relationship between prior practice count (`history_seen`) and recall."""
    _configure_plot_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    bins = [0, 1, 2, 3, 5, 10, 20, 50, 100, np.inf]
    labels = ["1", "2", "3", "4–5", "6–10", "11–20", "21–50", "51–100", "100+"]

    history_accuracy = (
        df["history_accuracy"]
        if "history_accuracy" in df.columns
        else np.where(df["history_seen"] > 0, df["history_correct"] / df["history_seen"], 0.0)
    )

    tmp = pd.DataFrame(
        {
            "p_recall": df["p_recall"].values,
            "seen_bin": pd.cut(df["history_seen"], bins=bins, labels=labels),
            "acc_tier": pd.cut(
                history_accuracy,
                bins=[-0.01, 0.70, 0.90, 1.01],
                labels=["Low Prior Accuracy (<=70%)", "Medium Prior Accuracy (70–90%)", "High Prior Accuracy (>90%)"],
            ),
        }
    )

    overall = (
        tmp.groupby("seen_bin", observed=True)["p_recall"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    overall["ci95"] = 1.96 * overall["std"] / np.sqrt(overall["count"].clip(lower=1))

    by_tier = (
        tmp.groupby(["seen_bin", "acc_tier"], observed=True)["p_recall"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left panel: Overall mean p_recall by history_seen bucket
    ax1 = axes[0]
    x = np.arange(len(overall))
    ax1.plot(x, overall["mean"], color="#0F766E", marker="s", linewidth=2.5, markersize=7, label="Mean Recall Probability")
    ax1.fill_between(
        x,
        overall["mean"] - overall["ci95"],
        overall["mean"] + overall["ci95"],
        color="#14B8A6",
        alpha=0.22,
        label="95% Confidence Interval",
    )
    for xi, val in zip(x, overall["mean"]):
        ax1.annotate(f"{val:.3f}", (xi, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#115E59")
    ax1.set_xticks(x)
    ax1.set_xticklabels(overall["seen_bin"], rotation=25, ha="right")
    ax1.set_xlabel("Prior Practice Count (history_seen)")
    ax1.set_ylabel("Mean Recall Probability (p_recall)")
    ax1.set_ylim(max(0.0, overall["mean"].min() - 0.04), min(1.0, overall["mean"].max() + 0.04))
    ax1.set_title("Overall Recall vs. Prior Practice Count")
    ax1.legend(loc="lower right", frameon=True)

    # Right panel: Recall vs history_seen stratified by prior accuracy tier
    ax2 = axes[1]
    tier_palette = {
        "Low Prior Accuracy (<=70%)": "#DC2626",
        "Medium Prior Accuracy (70–90%)": "#D97706",
        "High Prior Accuracy (>90%)": "#16A34A",
    }
    label_to_pos = {lbl: idx for idx, lbl in enumerate(labels)}
    for tier_name, color in tier_palette.items():
        sub = by_tier[by_tier["acc_tier"] == tier_name].copy()
        sub["x_pos"] = sub["seen_bin"].astype(str).map(label_to_pos)
        sub = sub.sort_values("x_pos")
        ax2.plot(
            sub["x_pos"],
            sub["p_recall"],
            marker="o",
            linewidth=2.2,
            label=tier_name,
            color=color,
        )
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_xlabel("Prior Practice Count (history_seen)")
    ax2.set_ylabel("Mean Recall Probability (p_recall)")
    ax2.set_title("Recall by Practice Count & Prior Accuracy Tier")
    ax2.legend(loc="lower left", frameon=True, fontsize=9)

    fig.suptitle("How Prior Practice History Shapes Word Recall", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def generate_all_eda_charts(
    df: pd.DataFrame,
    charts_dir: Path = CHARTS_DIR,
    show: bool = False,
) -> list[Path]:
    """Generate and save all 3 required EDA charts."""
    charts_dir = Path(charts_dir)
    paths = [
        plot_p_recall_distribution(df, charts_dir / "01_p_recall_distribution.png", show=show),
        plot_forgetting_curve(df, charts_dir / "02_forgetting_curve_delta.png", show=show),
        plot_practice_history_vs_recall(df, charts_dir / "03_practice_history_vs_recall.png", show=show),
    ]
    return paths
