"""Duolingo-inspired CSS & HTML card helpers for Phase 2 StudyStreak AI."""

from __future__ import annotations

import html
from datetime import date, timedelta
from typing import Any, Dict, List

import pandas as pd

# Gamified accent palette
FLAME_ORANGE = "#FF9600"
PRIMARY_GREEN = "#58CC02"
PRIMARY_GREEN_DARK = "#46A302"
HIGH_RISK_CORAL = "#FF4B4B"
MEDIUM_RISK_AMBER = "#F59E0B"
INFO_BLUE = "#1CB0F6"


def get_custom_css() -> str:
    """Return adaptive Light/Dark mode CSS with rounded cards and Duolingo accents."""
    return f"""
    <style>
    .block-container {{
        padding-top: 1.15rem;
        padding-bottom: 2.75rem;
        max-width: 1180px;
    }}

    /* Gamified Primary Buttons */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {{
        background-color: {PRIMARY_GREEN} !important;
        border: none !important;
        border-bottom: 4px solid {PRIMARY_GREEN_DARK} !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.55rem 1.1rem !important;
        transition: transform 0.08s ease, filter 0.12s ease !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {{
        filter: brightness(1.06);
        transform: translateY(-1px);
    }}
    div.stButton > button[kind="secondary"] {{
        border-radius: 12px !important;
        font-weight: 600 !important;
    }}

    /* Cleaner Tabs */
    button[data-baseweb="tab"] {{
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        padding: 0.65rem 1.15rem !important;
    }}

    /* Hero Streak Banner */
    .hero-banner {{
        background: linear-gradient(135deg, rgba(255, 150, 0, 0.14) 0%, rgba(88, 204, 2, 0.10) 100%);
        border: 1.5px solid rgba(255, 150, 0, 0.35);
        border-radius: 20px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.06);
    }}
    .hero-top {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1.2rem;
    }}
    .hero-streak-block {{
        display: flex;
        align-items: center;
        gap: 1rem;
    }}
    .flame-orb {{
        width: 64px;
        height: 64px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 30%, #FFD43B, {FLAME_ORANGE});
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        box-shadow: 0 0 22px rgba(255, 150, 0, 0.50);
        flex-shrink: 0;
    }}
    .hero-streak-count {{
        font-size: 1.85rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        line-height: 1.1;
        color: {FLAME_ORANGE};
    }}
    .hero-streak-sub {{
        font-size: 0.85rem;
        opacity: 0.82;
        margin-top: 0.18rem;
    }}

    /* Status Badges */
    @keyframes pulseOrange {{
        0% {{ box-shadow: 0 0 0 0 rgba(255, 150, 0, 0.55); }}
        70% {{ box-shadow: 0 0 0 10px rgba(255, 150, 0, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(255, 150, 0, 0); }}
    }}
    .badge-locked {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background-color: {PRIMARY_GREEN};
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.88rem;
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        box-shadow: 0 3px 10px rgba(88, 204, 2, 0.35);
    }}
    .badge-urgent {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background-color: {FLAME_ORANGE};
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.88rem;
        padding: 0.42rem 0.95rem;
        border-radius: 999px;
        animation: pulseOrange 2s infinite;
    }}

    /* 7-Day Streak Strip */
    .week-strip {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }}
    .day-pill {{
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.25rem;
        min-width: 42px;
    }}
    .day-circle {{
        width: 34px;
        height: 34px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        font-weight: 800;
    }}
    .day-done {{
        background: {PRIMARY_GREEN};
        color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(88, 204, 2, 0.35);
    }}
    .day-today-pending {{
        border: 2.5px dashed {FLAME_ORANGE};
        background: rgba(255, 150, 0, 0.12);
        color: {FLAME_ORANGE};
    }}
    .day-missed {{
        border: 2px solid rgba(148, 163, 184, 0.45);
        background: rgba(148, 163, 184, 0.08);
        color: rgba(148, 163, 184, 0.7);
    }}
    .day-label {{
        font-size: 0.72rem;
        font-weight: 700;
        opacity: 0.78;
    }}

    /* Dual-Milestone Progress Bar */
    .milestone-wrap {{
        margin-top: 1.05rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
    }}
    .milestone-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.84rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    .milestone-track {{
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.22);
        overflow: visible;
    }}
    .milestone-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, {FLAME_ORANGE} 0%, {PRIMARY_GREEN} 100%);
        transition: width 0.35s ease;
    }}
    .milestone-tick {{
        position: absolute;
        left: 16.67%;
        top: -4px;
        width: 3px;
        height: 22px;
        background: {FLAME_ORANGE};
        border-radius: 2px;
    }}
    .milestone-labels {{
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        opacity: 0.78;
        margin-top: 0.35rem;
    }}

    /* Recommended Next Step Spotlight Card */
    .mission-spotlight {{
        background: linear-gradient(135deg, rgba(255, 75, 75, 0.11) 0%, rgba(255, 150, 0, 0.09) 100%);
        border: 1.5px solid rgba(255, 75, 75, 0.35);
        border-radius: 18px;
        padding: 1.25rem 1.45rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
    }}
    .mission-kicker {{
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {HIGH_RISK_CORAL};
        margin-bottom: 0.25rem;
    }}
    .mission-title {{
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }}

    /* Topic Card */
    .topic-card {{
        background: var(--secondary-background-color, rgba(148, 163, 184, 0.08));
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 16px;
        padding: 1.05rem 1.2rem 0.95rem 1.2rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.04);
    }}
    .topic-card-completed {{
        background: linear-gradient(135deg, rgba(88, 204, 2, 0.09) 0%, rgba(28, 176, 246, 0.04) 100%);
        border: 1.5px solid rgba(88, 204, 2, 0.48);
    }}
    .topic-card-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }}
    .subject-tag {{
        display: inline-block;
        font-size: 0.73rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background: rgba(28, 176, 246, 0.14);
        color: {INFO_BLUE};
    }}
    .risk-pill {{
        font-size: 0.75rem;
        font-weight: 800;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        color: #FFFFFF;
    }}
    .topic-title {{
        font-size: 1.12rem;
        font-weight: 800;
        margin: 0.25rem 0 0.5rem 0;
    }}
    .recall-bar-bg {{
        height: 8px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.22);
        overflow: hidden;
        margin-bottom: 0.45rem;
    }}
    .recall-bar-fill {{
        height: 100%;
        border-radius: 999px;
    }}
    .topic-meta {{
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        font-size: 0.80rem;
        opacity: 0.82;
        margin-bottom: 0.65rem;
    }}

    /* Green Mastery / Completion Progress Bar with Percentage Inside */
    .completion-track {{
        position: relative;
        width: 100%;
        height: 24px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.22);
        overflow: hidden;
    }}
    .completion-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, {PRIMARY_GREEN} 0%, #6CE014 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 0.77rem;
        font-weight: 800;
        white-space: nowrap;
        padding: 0 0.55rem;
        box-sizing: border-box;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.25);
        transition: width 0.35s ease;
    }}
    .completion-zero-label {{
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.77rem;
        font-weight: 800;
        opacity: 0.82;
    }}

    /* Overall Coursework Completion Summary Bar */
    .course-progress-card {{
        background: var(--secondary-background-color, rgba(88, 204, 2, 0.06));
        border: 1.5px solid rgba(88, 204, 2, 0.30);
        border-radius: 16px;
        padding: 0.95rem 1.25rem;
        margin-bottom: 1.05rem;
    }}
    .course-progress-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.92rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        flex-wrap: wrap;
        gap: 0.4rem;
    }}

    /* User Profile Pill in Sidebar */
    .profile-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(88, 204, 2, 0.14);
        border: 1px solid rgba(88, 204, 2, 0.4);
        color: {PRIMARY_GREEN};
        font-weight: 800;
        font-size: 0.82rem;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        margin-top: 0.25rem;
    }}

    /* Compact Syllabus Countdown Banner */
    .countdown-banner {{
        background: var(--secondary-background-color, rgba(28, 176, 246, 0.08));
        border: 1.5px solid rgba(28, 176, 246, 0.30);
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin-top: 1.15rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }}
    .countdown-banner-crunch {{
        background: linear-gradient(135deg, rgba(255, 75, 75, 0.12) 0%, rgba(255, 150, 0, 0.12) 100%);
        border: 1.5px solid rgba(255, 75, 75, 0.45);
    }}
    .countdown-stat {{
        font-size: 0.92rem;
        line-height: 1.45;
    }}

    /* Celebratory Pass Banner */
    .celebrate-banner {{
        background: linear-gradient(135deg, rgba(88, 204, 2, 0.20) 0%, rgba(28, 176, 246, 0.12) 100%);
        border: 2px solid {PRIMARY_GREEN};
        border-radius: 18px;
        padding: 1.15rem 1.4rem;
        margin: 0.8rem 0 1rem 0;
        box-shadow: 0 6px 20px rgba(88, 204, 2, 0.18);
    }}
    .celebrate-title {{
        font-size: 1.25rem;
        font-weight: 900;
        color: {PRIMARY_GREEN};
        margin-bottom: 0.25rem;
    }}

    /* Source Chunk Box (Tab 2 & Tab 4) */
    .source-box {{
        background: rgba(28, 176, 246, 0.08);
        border-left: 4px solid {INFO_BLUE};
        padding: 0.85rem 1rem;
        border-radius: 8px;
        font-size: 0.90rem;
        line-height: 1.55;
    }}

    /* Arena Topic Bar Badge */
    .arena-badge {{
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        border-radius: 14px;
        padding: 0.55rem 0.9rem;
        color: #FFFFFF;
        font-weight: 800;
        text-align: center;
    }}
    </style>
    """


def get_risk_color(recall_pct: float) -> str:
    """Return gamified hex color for recall probability percentage."""
    if recall_pct < 60.0:
        return HIGH_RISK_CORAL
    if recall_pct <= 80.0:
        return FLAME_ORANGE
    return PRIMARY_GREEN


def compute_last_7_days_strip(sessions_df: pd.DataFrame, base_minutes: int = 30) -> List[Dict[str, Any]]:
    """Return status dicts for each of the last 7 days for the Hero Streak Strip."""
    today = date.today()
    qualifying_dates = set()
    if not sessions_df.empty:
        daily = (
            sessions_df.groupby("date", as_index=False)
            .agg(
                total_minutes=("duration_minutes", "sum"),
                passed_quizzes=("passed_quiz", "sum"),
            )
        )
        for _, r in daily.iterrows():
            if int(r["total_minutes"]) >= base_minutes and int(r["passed_quizzes"]) >= 1:
                qualifying_dates.add(str(r["date"]))

    strip: List[Dict[str, Any]] = []
    for offset in range(6, -1, -1):
        d = today - timedelta(days=offset)
        d_str = d.isoformat()
        is_today = offset == 0
        done = d_str in qualifying_dates
        strip.append(
            {
                "date": d_str,
                "label": "Today" if is_today else d.strftime("%a"),
                "done": done,
                "is_today": is_today,
            }
        )
    return strip


def render_hero_streak_banner(
    streak_metrics: Dict[str, Any],
    week_strip: List[Dict[str, Any]],
) -> str:
    """Render the always-visible gamified Hero Streak Banner HTML."""
    streak_days = int(streak_metrics["base_streak_days"])
    longest = int(streak_metrics["longest_streak_days"])
    today_mins = int(streak_metrics["today_minutes"])
    today_quizzes = int(streak_metrics["today_passed_quizzes"])
    today_met = bool(streak_metrics["today_base_met"])
    full_pct = float(streak_metrics["full_target_pct"])
    fill_width = min(max(full_pct, 0.0), 100.0)

    day_word = "DAY" if streak_days == 1 else "DAYS"
    if today_met:
        status_html = '<span class="badge-locked">🔥 Today\'s Streak Locked In!</span>'
    else:
        status_html = '<span class="badge-urgent">⚡ Don\'t break the chain! Study 30m + pass 1 quiz today</span>'

    strip_html_parts = []
    for item in week_strip:
        if item["done"]:
            cls, icon = "day-circle day-done", "✓"
        elif item["is_today"]:
            cls, icon = "day-circle day-today-pending", "🔥"
        else:
            cls, icon = "day-circle day-missed", ""
        strip_html_parts.append(
            f'<div class="day-pill">'
            f'<div class="{cls}">{icon}</div>'
            f'<div class="day-label">{html.escape(item["label"])}</div>'
            f"</div>"
        )
    strip_html = "".join(strip_html_parts)

    base_check = "✅ 30m Base Reached" if today_mins >= 30 else f"⏳ {max(30 - today_mins, 0)}m to Base Streak"
    quiz_check = f"✅ {today_quizzes} Quiz Passed" if today_quizzes >= 1 else "⬜ Pass 1 Quiz (≥60%)"

    return f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div class="hero-streak-block">
                <div class="flame-orb">🔥</div>
                <div>
                    <div class="hero-streak-count">{streak_days} {day_word} STREAK</div>
                    <div class="hero-streak-sub">Best streak: <b>{longest} days</b> &nbsp;·&nbsp; {base_check} &nbsp;·&nbsp; {quiz_check}</div>
                    <div style="margin-top: 0.45rem;">{status_html}</div>
                </div>
            </div>
            <div class="week-strip">{strip_html}</div>
        </div>
        <div class="milestone-wrap">
            <div class="milestone-header">
                <span>⏱️ Today's Study Progress: <b>{today_mins} / 180 min</b> ({full_pct:.0f}% of Full Target)</span>
                <span>🎯 Base Streak: <b>30 min</b> &nbsp;|&nbsp; 🏆 Full Target: <b>180 min</b></span>
            </div>
            <div class="milestone-track">
                <div class="milestone-fill" style="width: {fill_width:.1f}%;"></div>
                <div class="milestone-tick" title="30 min Base Streak milestone"></div>
            </div>
            <div class="milestone-labels">
                <span>0m</span>
                <span style="margin-left: 11%; color: {FLAME_ORANGE}; font-weight: 800;">▲ 30m Base</span>
                <span>180m Full Target 🏆</span>
            </div>
        </div>
    </div>
    """


def render_green_completion_bar(pct: int, label_suffix: str = "Completed") -> str:
    """Render a custom Duolingo-green (#58CC02) progress bar with percentage inside."""
    pct_clamped = min(max(int(pct), 0), 100)
    label = f"{pct_clamped}% {html.escape(label_suffix)}"
    if pct_clamped < 22:
        # Keep short fills visible while rendering centered readable text across track
        fill_html = f'<div class="completion-fill" style="width: {pct_clamped}%; padding: 0;"></div>' if pct_clamped > 0 else ""
        return (
            f'<div class="completion-track">'
            f"{fill_html}"
            f'<div class="completion-zero-label">{label}</div>'
            f"</div>"
        )
    return (
        f'<div class="completion-track">'
        f'<div class="completion-fill" style="width: {pct_clamped}%;">{label}</div>'
        f"</div>"
    )


def render_coursework_completion_summary(completed_count: int, total_count: int) -> str:
    """Render the overall Coursework Completion summary bar at the top of Tab 1."""
    pct = int(round((completed_count / total_count) * 100)) if total_count > 0 else 0
    bar_html = render_green_completion_bar(pct, label_suffix="Mastered")
    return f"""
    <div class="course-progress-card">
        <div class="course-progress-top">
            <span>🎓 Overall Coursework Completion</span>
            <span style="color: {PRIMARY_GREEN};">{completed_count} / {total_count} Topics Completed — {pct}%</span>
        </div>
        {bar_html}
    </div>
    """


def render_topic_card_html(row: pd.Series, completed: bool = False) -> str:
    """Render a gamified Topic Card with recall bar + green completion bar."""
    recall_pct = float(row["predicted_recall_pct"])
    color = get_risk_color(recall_pct)
    subject = html.escape(str(row["subject"]))
    topic_name = html.escape(str(row["topic_name"]))
    risk_level = html.escape(str(row["risk_level"]))
    delta_days = float(row["delta_days"])
    seen = int(row["history_seen"])
    acc_pct = 0.0 if (seen == 0 and not completed) else float(row["history_accuracy_pct"])
    exam_date = html.escape(str(row["exam_date"]))
    if completed:
        comp_pct = 100
    elif seen == 0:
        comp_pct = 0
    else:
        comp_pct = int(row.get("completion_pct", round(acc_pct)))

    card_cls = "topic-card topic-card-completed" if completed else "topic-card"
    pill_html = (
        f'<span class="risk-pill" style="background-color: {PRIMARY_GREEN};">✅ Completed · {recall_pct:.0f}% Recall</span>'
        if completed
        else f'<span class="risk-pill" style="background-color: {color};">{recall_pct:.1f}% · {risk_level}</span>'
    )
    completion_bar = render_green_completion_bar(comp_pct, label_suffix="Completed")

    return f"""
    <div class="{card_cls}">
        <div class="topic-card-header">
            <span class="subject-tag">{subject}</span>
            {pill_html}
        </div>
        <div class="topic-title">{topic_name}</div>
        <div class="recall-bar-bg">
            <div class="recall-bar-fill" style="width: {min(max(recall_pct, 3.0), 100.0):.1f}%; background-color: {color};"></div>
        </div>
        <div class="topic-meta">
            <span>🕒 <b>{delta_days:.1f}d</b> ago</span>
            <span>🎯 <b>{acc_pct:.0f}%</b> ({seen} reps)</span>
            <span>🗓️ Exam: <b>{exam_date}</b></span>
        </div>
        {completion_bar}
    </div>
    """


def render_recommended_mission_html(top_row: pd.Series) -> str:
    """Render the #1 highest-risk topic spotlight card on Tab 1."""
    recall_pct = float(top_row["predicted_recall_pct"])
    topic_name = html.escape(str(top_row["topic_name"]))
    subject = html.escape(str(top_row["subject"]))
    delta_days = float(top_row["delta_days"])
    color = get_risk_color(recall_pct)

    return f"""
    <div class="mission-spotlight">
        <div class="mission-kicker">🎯 Recommended Next Step — Most At Risk Right Now</div>
        <div class="mission-title">{topic_name} <span style="font-size: 0.92rem; opacity: 0.72; font-weight: 600;">({subject})</span></div>
        <div style="font-size: 0.93rem; line-height: 1.5;">
            Predicted recall has dropped to <b style="color: {color};">{recall_pct:.1f}%</b>
            after <b>{delta_days:.1f} days</b> without review.
            Knock out a quick <b>30-minute focus block + 5-question recall quiz</b> in the
            <b>⚡ Study &amp; Quiz Arena</b> to rescue this memory!
        </div>
    </div>
    """


def render_syllabus_countdown_banner(countdown: Dict[str, Any]) -> str:
    """Render the compact bottom Syllabus Countdown banner (30-day early or Crunch Mode)."""
    if not countdown.get("earliest_exam_date"):
        return """
        <div class="countdown-banner">
            <div class="countdown-stat">
                <b>📅 Syllabus Countdown</b> — Add coursework topics with exam/quiz dates in <b>📚 My Notes &amp; PDFs</b> to calculate your daily study pace.
            </div>
        </div>
        """

    exam_date = html.escape(str(countdown["earliest_exam_date"]))
    exam_topic = html.escape(str(countdown["earliest_exam_topic"]))
    days_left = int(countdown["days_until_exam"])
    early_days = int(countdown["days_until_early_target"])
    crunch_mode = bool(countdown.get("crunch_mode", False))
    topics_day = countdown["recommended_topics_per_day"]
    mins_day = int(countdown["recommended_minutes_per_day"])

    if crunch_mode:
        day_label = "day" if days_left == 1 else "days"
        headline = (
            "⚡ Crunch Mode: Quiz/Exam is TODAY!"
            if days_left == 0
            else f"⚡ Crunch Mode: {days_left} {day_label} left until quiz/exam"
        )
        return f"""
        <div class="countdown-banner countdown-banner-crunch">
            <div class="countdown-stat">
                <div style="font-weight: 900; font-size: 1.02rem; color: {HIGH_RISK_CORAL}; margin-bottom: 0.15rem;">{headline}</div>
                <div>Next Quiz/Exam: <b>{exam_topic}</b> on <code>{exam_date}</code> — pacing directly against your remaining time!</div>
            </div>
            <div class="countdown-stat" style="text-align: right;">
                <div style="font-size: 0.78rem; text-transform: uppercase; opacity: 0.78; font-weight: 700;">Crunch Daily Pace</div>
                <div style="font-size: 1.05rem; font-weight: 900; color: {FLAME_ORANGE};">{topics_day} topics/day · ~{mins_day} mins/day</div>
            </div>
        </div>
        """

    return f"""
    <div class="countdown-banner">
        <div class="countdown-stat">
            <div style="font-weight: 800; font-size: 1.0rem; margin-bottom: 0.15rem;">📅 Syllabus Countdown (Finish 30 Days Early)</div>
            <div>Next Exam: <b>{exam_topic}</b> on <code>{exam_date}</code> (<b>{days_left} days</b> away · <b>{early_days}d</b> to 30-day early finish target)</div>
        </div>
        <div class="countdown-stat" style="text-align: right;">
            <div style="font-size: 0.78rem; text-transform: uppercase; opacity: 0.75; font-weight: 700;">Recommended Daily Pace</div>
            <div style="font-size: 1.05rem; font-weight: 900; color: {INFO_BLUE};">{topics_day} topics/day · ~{mins_day} mins/day</div>
        </div>
    </div>
    """
