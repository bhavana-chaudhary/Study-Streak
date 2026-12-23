"""Adaptive forgetting-curve scoring, tiered study streaks, and syllabus countdown."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.predict import predict_recall


def compute_delta_days(
    last_practiced_at: str | None,
    now: datetime | None = None,
) -> float:
    """Compute elapsed days since `last_practiced_at` ISO timestamp."""
    if not last_practiced_at:
        return 7.0
    ref_now = now or datetime.now(timezone.utc)
    try:
        ts = datetime.fromisoformat(str(last_practiced_at).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        delta_sec = max((ref_now - ts).total_seconds(), 0.0)
        return delta_sec / 86_400.0
    except ValueError:
        return 7.0


def classify_recall_risk(prob: float) -> Tuple[str, str]:
    """Return `(risk_label, badge_text)` based on predicted recall probability."""
    if prob < 0.60:
        return "High Risk", "🔴 High Risk (<60%)"
    if prob <= 0.80:
        return "Medium Risk", "🟡 Review Soon (60–80%)"
    return "Safe", "🟢 Strong (>80%)"


def compute_topic_completion(
    is_completed_flag: int,
    manual_reopened: int,
    history_seen: int,
    history_correct: int,
) -> Tuple[bool, int]:
    """Determine whether a topic is Completed and its completion/mastery percentage.

    A topic is Completed if `is_completed == 1` OR (`history_seen >= 5` AND
    `history_accuracy >= 0.85`), unless the user explicitly clicked Reopen
    (`manual_reopened == 1`).
    """
    acc = (history_correct / history_seen) if history_seen > 0 else 0.0
    if int(is_completed_flag) == 1:
        return True, 100
    if history_seen == 0:
        return False, 0
    if int(manual_reopened) == 1:
        pct = min(int(round(acc * 100.0)), 95)
        return False, pct
    if history_seen >= 5 and acc >= 0.85:
        return True, 100
    pct = min(int(round(acc * 100.0)), 99)
    return False, pct


def build_at_risk_dataframe(
    topics_df: pd.DataFrame,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Score every topic with `forgetting_model.pkl` and sort by lowest recall probability."""
    if topics_df.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "subject",
                "topic_name",
                "exam_date",
                "delta_days",
                "history_seen",
                "history_correct",
                "history_accuracy_pct",
                "predicted_recall",
                "predicted_recall_pct",
                "risk_level",
                "risk_badge",
                "is_completed_effective",
                "completion_pct",
            ]
        )

    rows = []
    for _, row in topics_df.iterrows():
        delta_days = compute_delta_days(row.get("last_practiced_at"), now=now)
        seen = int(row.get("history_seen") or 0)
        corr = int(row.get("history_correct") or 0)
        is_comp_flag = int(row.get("is_completed") or 0)
        manual_reopened = int(row.get("manual_reopened") or 0)

        # Safely guard ML inference against history_seen == 0 without mutating stored SQLite 0s
        model_seen = max(1, seen)
        model_corr = min(max(0, corr), model_seen)
        prob = predict_recall(delta_days=delta_days, history_seen=model_seen, history_correct=model_corr)
        risk_level, risk_badge = classify_recall_risk(prob)
        acc_pct = (corr / seen * 100.0) if seen > 0 else 0.0
        completed_bool, comp_pct = compute_topic_completion(is_comp_flag, manual_reopened, seen, corr)

        rows.append(
            {
                "id": int(row["id"]),
                "subject": row["subject"],
                "topic_name": row["topic_name"],
                "exam_date": row["exam_date"],
                "delta_days": round(delta_days, 2),
                "history_seen": seen,
                "history_correct": corr,
                "history_accuracy_pct": round(acc_pct, 1),
                "predicted_recall": round(prob, 4),
                "predicted_recall_pct": round(prob * 100.0, 1),
                "risk_level": risk_level,
                "risk_badge": risk_badge,
                "is_completed_effective": completed_bool,
                "completion_pct": comp_pct,
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values(by=["predicted_recall", "delta_days"], ascending=[True, False]).reset_index(drop=True)


def compute_streak_metrics(
    sessions_df: pd.DataFrame,
    base_minutes: int = 30,
    full_target_minutes: int = 180,
    today: date | None = None,
) -> Dict[str, Any]:
    """Compute Base Streak (>=30 mins AND >=1 passed quiz) and Full Target (180 mins) progress."""
    ref_today = today or date.today()

    if sessions_df.empty:
        return {
            "base_streak_days": 0,
            "longest_streak_days": 0,
            "today_minutes": 0,
            "today_passed_quizzes": 0,
            "today_base_met": False,
            "full_target_minutes": full_target_minutes,
            "full_target_progress": 0.0,
            "full_target_pct": 0.0,
        }

    daily = (
        sessions_df.groupby("date", as_index=False)
        .agg(
            total_minutes=("duration_minutes", "sum"),
            passed_quizzes=("passed_quiz", "sum"),
        )
    )
    daily["qualifies_base"] = (daily["total_minutes"] >= base_minutes) & (daily["passed_quizzes"] >= 1)

    qualifying_dates = {
        date.fromisoformat(str(d))
        for d, ok in zip(daily["date"], daily["qualifies_base"])
        if ok
    }

    # Today's numbers
    today_row = daily[daily["date"] == ref_today.isoformat()]
    today_minutes = int(today_row["total_minutes"].sum()) if not today_row.empty else 0
    today_passed = int(today_row["passed_quizzes"].sum()) if not today_row.empty else 0
    today_base_met = (today_minutes >= base_minutes) and (today_passed >= 1)

    # Current streak: start from today if met, else yesterday if streak is still alive
    cursor = ref_today if ref_today in qualifying_dates else (ref_today - timedelta(days=1))
    current_streak = 0
    while cursor in qualifying_dates:
        current_streak += 1
        cursor -= timedelta(days=1)

    # Longest historical streak
    longest_streak = 0
    if qualifying_dates:
        sorted_dates = sorted(qualifying_dates)
        run = 1
        longest_streak = 1
        for prev_d, curr_d in zip(sorted_dates, sorted_dates[1:]):
            if (curr_d - prev_d).days == 1:
                run += 1
                longest_streak = max(longest_streak, run)
            else:
                run = 1

    progress_ratio = min(today_minutes / float(full_target_minutes), 1.0)
    return {
        "base_streak_days": current_streak,
        "longest_streak_days": longest_streak,
        "today_minutes": today_minutes,
        "today_passed_quizzes": today_passed,
        "today_base_met": today_base_met,
        "full_target_minutes": full_target_minutes,
        "full_target_progress": round(progress_ratio, 4),
        "full_target_pct": round(progress_ratio * 100.0, 1),
    }


def compute_syllabus_countdown(
    topics_df: pd.DataFrame,
    at_risk_df: pd.DataFrame,
    early_buffer_days: int = 30,
    minutes_per_topic_review: int = 45,
    today: date | None = None,
) -> Dict[str, Any]:
    """Compute days until earliest exam/quiz and daily study pace.

    If the earliest exam is > 30 days away, paces to finish 30 days early.
    If <= 30 days away, switches into Crunch Mode and paces directly against
    the remaining days (safely guarded against zero or negative days).
    """
    ref_today = today or date.today()
    if topics_df.empty:
        return {
            "earliest_exam_date": None,
            "earliest_exam_topic": None,
            "days_until_exam": 0,
            "days_until_early_target": 0,
            "crunch_mode": False,
            "total_topics": 0,
            "at_risk_topics": 0,
            "recommended_topics_per_day": 0.0,
            "recommended_minutes_per_day": 0,
        }

    parsed_exams = []
    for _, row in topics_df.iterrows():
        try:
            d = date.fromisoformat(str(row["exam_date"]))
            parsed_exams.append((d, row["topic_name"], row["subject"]))
        except ValueError:
            continue

    if not parsed_exams:
        return {
            "earliest_exam_date": None,
            "earliest_exam_topic": None,
            "days_until_exam": 0,
            "days_until_early_target": 0,
            "crunch_mode": False,
            "total_topics": int(len(topics_df)),
            "at_risk_topics": 0,
            "recommended_topics_per_day": 0.0,
            "recommended_minutes_per_day": 0,
        }

    future_exams = [e for e in parsed_exams if e[0] >= ref_today]
    earliest_date, earliest_topic, earliest_subject = min(future_exams or parsed_exams, key=lambda x: x[0])

    days_until_exam = max((earliest_date - ref_today).days, 0)
    crunch_mode = days_until_exam <= early_buffer_days
    pace_days = max(days_until_exam, 1) if crunch_mode else max(days_until_exam - early_buffer_days, 1)
    days_until_early_target = days_until_exam if crunch_mode else max(days_until_exam - early_buffer_days, 0)

    total_topics = int(len(topics_df))
    at_risk_count = int((at_risk_df["predicted_recall"] <= 0.80).sum()) if not at_risk_df.empty else total_topics

    # Plan to review every topic (plus an extra pass for high-risk topics) over the active pace window
    high_risk_count = int((at_risk_df["predicted_recall"] < 0.60).sum()) if not at_risk_df.empty else 0
    total_review_units = max(total_topics + high_risk_count, 1)

    rec_topics_per_day = round(total_review_units / pace_days, 2)
    rec_minutes_per_day = max(30, int(np.ceil(rec_topics_per_day * minutes_per_topic_review)))

    return {
        "earliest_exam_date": earliest_date.isoformat(),
        "earliest_exam_topic": f"{earliest_topic} ({earliest_subject})",
        "days_until_exam": days_until_exam,
        "days_until_early_target": days_until_early_target,
        "crunch_mode": crunch_mode,
        "total_topics": total_topics,
        "at_risk_topics": at_risk_count,
        "recommended_topics_per_day": rec_topics_per_day,
        "recommended_minutes_per_day": rec_minutes_per_day,
    }


def build_daily_study_series(
    sessions_df: pd.DataFrame,
    days: int = 14,
    today: date | None = None,
) -> pd.DataFrame:
    """Return a contiguous 14-day DataFrame of daily study minutes & passed quizzes."""
    ref_today = today or date.today()
    date_list = [(ref_today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
    base = pd.DataFrame({"date": date_list})

    if sessions_df.empty:
        base["duration_minutes"] = 0
        base["passed_quizzes"] = 0
        return base

    agg = (
        sessions_df.groupby("date", as_index=False)
        .agg(
            duration_minutes=("duration_minutes", "sum"),
            passed_quizzes=("passed_quiz", "sum"),
        )
    )
    merged = base.merge(agg, on="date", how="left").fillna({"duration_minutes": 0, "passed_quizzes": 0})
    merged["duration_minutes"] = merged["duration_minutes"].astype(int)
    merged["passed_quizzes"] = merged["passed_quizzes"].astype(int)
    return merged


def simulate_forgetting_curve(
    history_seen: int,
    history_correct: int,
    max_days: int = 60,
) -> pd.DataFrame:
    """Simulate recall probability over 0..max_days using `forgetting_model.pkl`."""
    days = np.linspace(0.0, float(max_days), num=max_days + 1)
    probs = [
        predict_recall(delta_days=float(d), history_seen=max(history_seen, 1), history_correct=min(history_correct, max(history_seen, 1)))
        for d in days
    ]
    return pd.DataFrame({"delta_days": days, "predicted_recall": probs, "predicted_recall_pct": [p * 100.0 for p in probs]})
