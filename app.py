"""Phase 2: Duolingo-Inspired College Study-Streak & Spaced-Repetition App.

Features lightweight multi-user profiles (`username`) and In Progress vs. Completed
topic tracking backed by SQLite + Phase 1 `forgetting_model.pkl` + TF-IDF RAG.
"""

from __future__ import annotations

import html
import time
from datetime import date, timedelta

import matplotlib.pyplot as plt
import streamlit as st

from src.analytics import (
    build_at_risk_dataframe,
    build_daily_study_series,
    compute_streak_metrics,
    compute_syllabus_countdown,
    simulate_forgetting_curve,
)
from src.config import BEST_MODEL_PATH, STUDY_DB_PATH
from src.db import (
    DEFAULT_USERNAME,
    add_topic,
    get_all_topics,
    get_existing_usernames,
    get_quiz_attempts,
    get_rag_evaluation_summary,
    get_rag_evaluations,
    get_study_sessions,
    get_topic_sql_insights,
    init_db,
    normalize_username,
    record_quiz_attempts,
    record_study_session,
    reset_db,
    save_rag_evaluation,
    seed_demo_coursework_data,
    set_topic_completed,
    update_topic_notes,
    update_topic_practice_stats,
)
from src.rag_quiz import (
    MissingAPIKeyError,
    QuizGenerationError,
    extract_text_from_pdf,
    generate_micro_quiz,
    get_gemini_api_key,
    retrieve_relevant_chunks,
)
from src.ui_styles import (
    FLAME_ORANGE,
    HIGH_RISK_CORAL,
    INFO_BLUE,
    PRIMARY_GREEN,
    compute_last_7_days_strip,
    get_custom_css,
    get_risk_color,
    render_coursework_completion_summary,
    render_hero_streak_banner,
    render_recommended_mission_html,
    render_syllabus_countdown_banner,
    render_topic_card_html,
)

# ---------------------------------------------------------------------------
# Page Setup & Gamified Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="StudyStreak AI | Spaced-Repetition Arena",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(get_custom_css(), unsafe_allow_html=True)

# Initialize SQLite schema & auto-migrate existing DBs
init_db()

# Read persisted username from URL query params so browser refreshes keep the active profile
url_username = normalize_username(st.query_params.get("user", DEFAULT_USERNAME))

# Initialize session state keys
st.session_state.setdefault("active_username", url_username)
if st.query_params.get("user") != st.session_state["active_username"]:
    st.query_params["user"] = st.session_state["active_username"]
st.session_state.setdefault("user_cleared_demo", False)
st.session_state.setdefault("selected_topic_id", None)
st.session_state.setdefault("loaded_topic_notice", "")
st.session_state.setdefault("last_saved_topic_msg", "")
st.session_state.setdefault("active_quiz", None)
st.session_state.setdefault("active_quiz_chunks", [])
st.session_state.setdefault("active_quiz_topic_id", None)
st.session_state.setdefault("active_quiz_topic_name", "")
st.session_state.setdefault("quiz_result", None)
st.session_state.setdefault("celebrate_pass", False)
st.session_state.setdefault("generated_quiz_history", [])
st.session_state.setdefault("timer_running", False)
st.session_state.setdefault("timer_start_ts", None)
st.session_state.setdefault("timer_target_mins", 30)
st.session_state.setdefault("logged_minutes_prefill", 30)


def _clear_user_transient_state() -> None:
    """Reset per-profile UI selections when switching usernames."""
    st.session_state["selected_topic_id"] = None
    st.session_state.pop("arena_topic_selector", None)
    st.session_state["active_quiz"] = None
    st.session_state["active_quiz_chunks"] = []
    st.session_state["active_quiz_topic_id"] = None
    st.session_state["active_quiz_topic_name"] = ""
    st.session_state["quiz_result"] = None
    st.session_state["generated_quiz_history"] = []
    st.session_state["loaded_topic_notice"] = ""
    st.session_state["last_saved_topic_msg"] = ""


# ---------------------------------------------------------------------------
# Sidebar: Clean User Profile Switcher + Collapsible Admin Expanders
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔥 StudyStreak AI")
    st.caption("Adaptive Spaced-Repetition & RAG Companion")

    # Lightweight Multi-User Profile Box (Always Accessible at Top of Sidebar)
    st.markdown("#### 👤 User Profile")
    raw_user_input = st.text_input(
        "Username",
        value=st.session_state["active_username"],
        placeholder="e.g., demo, bhavana, guest",
        help="Enter any username to isolate your own topics, streaks, and quiz history. Default is 'demo'.",
        key="profile_username_input",
    )
    active_username = normalize_username(raw_user_input)
    if active_username != st.session_state["active_username"]:
        st.session_state["active_username"] = active_username
        st.query_params["user"] = active_username
        st.session_state["user_cleared_demo"] = False
        _clear_user_transient_state()
        st.rerun()

    st.markdown(
        f'<div class="profile-pill">👤 Active Profile: {html.escape(active_username)}</div>',
        unsafe_allow_html=True,
    )
    existing_users = get_existing_usernames()
    if existing_users:
        st.caption(f"Saved profiles: `{', '.join(existing_users)}`")

    st.divider()

    with st.expander("🔑 Gemini API Key", expanded=False):
        sidebar_api_key = st.text_input(
            "GEMINI_API_KEY",
            type="password",
            placeholder="Paste key or set in .env",
            help="Used to generate grounded 5-question recall quizzes.",
        )
        resolved_api_key = get_gemini_api_key(sidebar_api_key)
        if resolved_api_key:
            st.success("API key active ✅")
        else:
            st.info("Add a key here or in `.env` to generate AI quizzes.")

    with st.expander("📚 Demo Coursework & Database", expanded=False):
        st.caption(f"SQLite DB: `{STUDY_DB_PATH.name}` · User: `{active_username}`")
        if st.button("Load Demo Coursework Data", type="primary", width="stretch"):
            res = seed_demo_coursework_data(force=False, username=active_username)
            if res["already_seeded"]:
                st.info(f"Profile `{active_username}` already has coursework. Use Reset below to refresh.")
            else:
                st.session_state["user_cleared_demo"] = False
                st.success(f"Loaded {res['topics_added']} Data Science topics for `{active_username}`!")
                st.rerun()
        if st.button("Reset & Re-seed Demo Data", width="stretch"):
            res = seed_demo_coursework_data(force=True, username=active_username)
            st.session_state["user_cleared_demo"] = False
            _clear_user_transient_state()
            st.success(f"Reset profile `{active_username}` with {res['topics_added']} demo topics.")
            st.rerun()
        if st.button("Clear My Profile Data", width="stretch"):
            reset_db(username=active_username)
            if active_username == DEFAULT_USERNAME:
                st.session_state["user_cleared_demo"] = True
            _clear_user_transient_state()
            st.warning(f"Cleared all data for `{active_username}`.")
            st.rerun()

    with st.expander("🤖 Phase 1 Model Status", expanded=False):
        if BEST_MODEL_PATH.exists():
            st.success("`forgetting_model.pkl` active ✅")
            st.caption("HistGradientBoostingRegressor trained on 500k Duolingo traces (GroupShuffleSplit by user_id).")
        else:
            st.error("Missing `models/forgetting_model.pkl`. Run `python -m src.run_phase1`.")


# ---------------------------------------------------------------------------
# Auto-Seed Default `'demo'` Profile on First Load (Recruiter-Friendly!)
# ---------------------------------------------------------------------------
topics_df = get_all_topics(username=active_username)
if (
    active_username == DEFAULT_USERNAME
    and topics_df.empty
    and not st.session_state["user_cleared_demo"]
):
    seed_demo_coursework_data(force=False, username=DEFAULT_USERNAME)
    topics_df = get_all_topics(username=active_username)

# Load User-Scoped SQLite Data & Score with Phase 1 Model
sessions_df = get_study_sessions(username=active_username)
at_risk_df = build_at_risk_dataframe(topics_df)
streak_metrics = compute_streak_metrics(sessions_df, base_minutes=30, full_target_minutes=180)
countdown = compute_syllabus_countdown(topics_df, at_risk_df, early_buffer_days=30)
week_strip = compute_last_7_days_strip(sessions_df, base_minutes=30)

# Partition topics cleanly into In Progress vs. Completed
if not at_risk_df.empty:
    in_progress_df = at_risk_df[~at_risk_df["is_completed_effective"]].reset_index(drop=True)
    completed_df = at_risk_df[at_risk_df["is_completed_effective"]].reset_index(drop=True)

    # Default selection prioritizes #1 most at-risk In Progress topic
    valid_ids = [int(x) for x in at_risk_df["id"].tolist()]
    default_pick = int(in_progress_df.iloc[0]["id"]) if not in_progress_df.empty else valid_ids[0]
    if st.session_state["selected_topic_id"] not in valid_ids:
        st.session_state["selected_topic_id"] = default_pick
    if st.session_state.get("arena_topic_selector") not in valid_ids:
        st.session_state["arena_topic_selector"] = st.session_state["selected_topic_id"]
else:
    in_progress_df = at_risk_df
    completed_df = at_risk_df
    st.session_state["selected_topic_id"] = None
    st.session_state.pop("arena_topic_selector", None)


# ---------------------------------------------------------------------------
# Always-Visible Hero Streak Banner (Above All Tabs)
# ---------------------------------------------------------------------------
st.markdown(render_hero_streak_banner(streak_metrics, week_strip), unsafe_allow_html=True)

# Celebratory balloons right after passing a quiz
if st.session_state["celebrate_pass"]:
    st.balloons()
    st.session_state["celebrate_pass"] = False


# ---------------------------------------------------------------------------
# Zero-Confusion 4-Tab Flow
# ---------------------------------------------------------------------------
tab_mission, tab_arena, tab_notes, tab_analytics = st.tabs(
    [
        "🏠 Today's Mission",
        "⚡ Study & Quiz Arena",
        "📚 My Notes & PDFs",
        "📊 Analytics & RAG Audit",
    ]
)


# ===========================================================================
# TAB 1: 🏠 TODAY'S MISSION
# ===========================================================================
with tab_mission:
    if st.session_state["loaded_topic_notice"]:
        st.success(st.session_state["loaded_topic_notice"], icon="⚡")
        st.session_state["loaded_topic_notice"] = ""

    if at_risk_df.empty:
        st.info(
            f"👋 Welcome, **{active_username}**! Your profile has no topics yet. "
            "Upload your own lecture PDFs in **📚 My Notes & PDFs**, or open **📚 Demo Coursework & Database** "
            "in the left sidebar and click **Load Demo Coursework Data** to test-drive with sample coursework.",
        )
    else:
        # 1. Overall Coursework Completion Summary Bar
        st.markdown(
            render_coursework_completion_summary(len(completed_df), len(at_risk_df)),
            unsafe_allow_html=True,
        )

        # 2. Prominent Recommended Next Step spotlight card (#1 most at risk In Progress)
        spotlight_source = in_progress_df if not in_progress_df.empty else at_risk_df
        top_risk = spotlight_source.iloc[0]
        if in_progress_df.empty:
            st.success(
                "🏆 Every topic in your syllabus is marked **Completed**! "
                "Keep your memory sharp by reviewing the lowest-recall topic below.",
            )
        st.markdown(render_recommended_mission_html(top_risk), unsafe_allow_html=True)
        cta_col1, cta_col2 = st.columns([1.4, 2.6])
        with cta_col1:
            if st.button(
                f"⚡ Study '{top_risk['topic_name']}' Now →",
                type="primary",
                width="stretch",
                key="hero_study_top_btn",
            ):
                st.session_state["selected_topic_id"] = int(top_risk["id"])
                st.session_state["arena_topic_selector"] = int(top_risk["id"])
                st.session_state["loaded_topic_notice"] = (
                    f"Loaded **{top_risk['topic_name']}** into **Tab 2 (⚡ Study & Quiz Arena)**! "
                    "Click the **⚡ Study & Quiz Arena** tab above to start your session."
                )
                st.rerun()
        with cta_col2:
            st.caption(
                "Clicking loads this topic directly into **Tab 2 (⚡ Study & Quiz Arena)** where you can log minutes & take a 5-question recall quiz."
            )

        # 3. 🚀 In Progress Topics Section (Sorted by Highest Forgetting Risk)
        st.markdown(f"#### 🚀 In Progress Topics ({len(in_progress_df)})")
        if in_progress_df.empty:
            st.caption("All caught up — zero topics currently in progress!")
        else:
            for i in range(0, len(in_progress_df), 2):
                cols = st.columns(2, gap="medium")
                for col_idx in range(2):
                    row_idx = i + col_idx
                    if row_idx >= len(in_progress_df):
                        break
                    row = in_progress_df.iloc[row_idx]
                    tid = int(row["id"])
                    with cols[col_idx]:
                        st.markdown(render_topic_card_html(row, completed=False), unsafe_allow_html=True)
                        b_study, b_done = st.columns([1.55, 1.0], gap="small")
                        btn_type = "primary" if float(row["predicted_recall_pct"]) < 60.0 else "secondary"
                        if b_study.button(
                            "Study This Topic →",
                            key=f"study_card_btn_{tid}",
                            type=btn_type,
                            width="stretch",
                        ):
                            st.session_state["selected_topic_id"] = tid
                            st.session_state["arena_topic_selector"] = tid
                            st.session_state["loaded_topic_notice"] = (
                                f"Loaded **{row['topic_name']}** into **Tab 2 (⚡ Study & Quiz Arena)**! "
                                "Switch to **⚡ Study & Quiz Arena** above to begin."
                            )
                            st.rerun()
                        if b_done.button(
                            "Mark Done ✓",
                            key=f"mark_done_btn_{tid}",
                            type="secondary",
                            width="stretch",
                        ):
                            set_topic_completed(tid, True)
                            st.session_state["loaded_topic_notice"] = (
                                f"🎉 Marked **{row['topic_name']}** as Completed!"
                            )
                            st.rerun()

        st.divider()

        # 4. ✅ Completed Topics Section
        st.markdown(f"#### ✅ Completed Topics ({len(completed_df)})")
        if completed_df.empty:
            st.caption(
                "No completed topics yet — reach **≥ 85% accuracy** across **5+ reps**, or click **Mark Done ✓** on any topic above."
            )
        else:
            for i in range(0, len(completed_df), 2):
                cols = st.columns(2, gap="medium")
                for col_idx in range(2):
                    row_idx = i + col_idx
                    if row_idx >= len(completed_df):
                        break
                    row = completed_df.iloc[row_idx]
                    tid = int(row["id"])
                    with cols[col_idx]:
                        st.markdown(render_topic_card_html(row, completed=True), unsafe_allow_html=True)
                        b_rev, b_reopen = st.columns([1.55, 1.0], gap="small")
                        if b_rev.button(
                            "Review Topic →",
                            key=f"review_done_btn_{tid}",
                            type="secondary",
                            width="stretch",
                        ):
                            st.session_state["selected_topic_id"] = tid
                            st.session_state["arena_topic_selector"] = tid
                            st.session_state["loaded_topic_notice"] = (
                                f"Loaded **{row['topic_name']}** into **Tab 2 (⚡ Study & Quiz Arena)** for a refresher quiz!"
                            )
                            st.rerun()
                        if b_reopen.button(
                            "Reopen",
                            key=f"reopen_btn_{tid}",
                            type="secondary",
                            width="stretch",
                        ):
                            set_topic_completed(tid, False)
                            st.session_state["loaded_topic_notice"] = (
                                f"Reopened **{row['topic_name']}** — moved back to **🚀 In Progress Topics**."
                            )
                            st.rerun()

    # 5. Compact Syllabus Countdown Banner at the Bottom
    st.markdown(render_syllabus_countdown_banner(countdown), unsafe_allow_html=True)


# ===========================================================================
# TAB 2: ⚡ STUDY & QUIZ ARENA
# ===========================================================================
with tab_arena:
    if at_risk_df.empty:
        st.info(
            f"No coursework topics yet for **{active_username}**! Add your first lecture PDF or notes in **📚 My Notes & PDFs** "
            "(or load demo coursework from the sidebar) to enter the Study Arena."
        )
    else:
        # Step 1: Compact Topic Selector Bar + Live Recall Badge
        st.markdown("#### 1️⃣ Choose Your Target Topic")
        topic_ids_ordered = [int(x) for x in at_risk_df["id"].tolist()]
        label_map = {
            int(r["id"]): (
                f"{'✅ ' if r['is_completed_effective'] else '🚀 '}"
                f"{r['topic_name']} ({r['subject']}) — {r['predicted_recall_pct']:.1f}% recall"
            )
            for _, r in at_risk_df.iterrows()
        }

        sel_col, badge_col = st.columns([2.6, 1.0], gap="medium")
        with sel_col:
            chosen_topic_id = st.selectbox(
                "Target Topic",
                options=topic_ids_ordered,
                format_func=lambda tid: label_map[tid],
                label_visibility="collapsed",
                key="arena_topic_selector",
            )
            st.session_state["selected_topic_id"] = int(chosen_topic_id)

        topic_row = topics_df[topics_df["id"] == chosen_topic_id].iloc[0]
        risk_row = at_risk_df[at_risk_df["id"] == chosen_topic_id].iloc[0]
        recall_pct = float(risk_row["predicted_recall_pct"])
        badge_color = get_risk_color(recall_pct)

        with badge_col:
            st.markdown(
                f"""
                <div class="arena-badge" style="background-color: {badge_color};">
                    <div style="font-size: 1.05rem;">{recall_pct:.1f}% Recall</div>
                    <div style="font-size: 0.74rem; opacity: 0.92;">{html.escape(str(risk_row['risk_level']))} · {risk_row['delta_days']:.1f}d ago</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # Step 2: Clean Study Timer / Minutes Logged Bar
        st.markdown("#### 2️⃣ Log Your Focus Block")
        tm_col1, tm_col2, tm_col3 = st.columns([1.1, 1.4, 1.1], gap="medium")
        with tm_col1:
            pomodoro_preset = st.selectbox(
                "Timer Preset (min)",
                [25, 30, 45, 60],
                index=1,
            )
        with tm_col2:
            st.write("")
            if not st.session_state["timer_running"]:
                if st.button("▶️ Start Focus Timer", width="stretch"):
                    st.session_state["timer_running"] = True
                    st.session_state["timer_start_ts"] = time.time()
                    st.session_state["timer_target_mins"] = pomodoro_preset
                    st.rerun()
            else:
                elapsed_sec = int(time.time() - (st.session_state["timer_start_ts"] or time.time()))
                target_sec = int(st.session_state["timer_target_mins"]) * 60
                remaining_sec = max(target_sec - elapsed_sec, 0)
                st.info(
                    f"⏱️ Elapsed: **{elapsed_sec // 60}m {elapsed_sec % 60:02d}s** · "
                    f"Left: **{remaining_sec // 60}m {remaining_sec % 60:02d}s**"
                )
                tb1, tb2 = st.columns(2)
                if tb1.button("🔄 Refresh", width="stretch"):
                    st.rerun()
                if tb2.button("⏹️ Stop & Fill", type="primary", width="stretch"):
                    st.session_state["logged_minutes_prefill"] = max(1, round(elapsed_sec / 60))
                    st.session_state["timer_running"] = False
                    st.session_state["timer_start_ts"] = None
                    st.rerun()
        with tm_col3:
            study_minutes = st.number_input(
                "Minutes Studied",
                min_value=5,
                max_value=360,
                value=int(st.session_state["logged_minutes_prefill"]),
                step=5,
                help="30+ total mins today + 1 passed quiz locks in your Base Streak!",
            )

        st.divider()

        # Step 3: Start 5-Question Recall Quiz
        st.markdown("#### 3️⃣ Proof-of-Work Micro-Quiz (Pass ≥ 60% to Lock In Streak)")
        focus_subtopic = st.text_input(
            "Optional Subtopic Focus",
            placeholder="Optional: e.g., characteristic equation, LEFT JOIN WHERE trap (leave blank for full topic)",
            label_visibility="collapsed",
        )

        act1, act2 = st.columns([2.2, 1.0], gap="medium")
        if act1.button("✨ Start 5-Question Recall Quiz", type="primary", width="stretch"):
            try:
                with st.spinner("Retrieving top TF-IDF note chunks & generating your 5-question quiz..."):
                    # Intentionally uses default model_name in src/rag_quiz.py (gemini-3.5-flash-lite)
                    quiz_items, chunks = generate_micro_quiz(
                        topic_name=str(topic_row["topic_name"]),
                        notes_text=str(topic_row["notes_text"]),
                        focus_query=focus_subtopic,
                        api_key=sidebar_api_key,
                        num_questions=5,
                        top_k=4,
                    )
                st.session_state["active_quiz"] = quiz_items
                st.session_state["active_quiz_chunks"] = chunks
                st.session_state["active_quiz_topic_id"] = int(chosen_topic_id)
                st.session_state["active_quiz_topic_name"] = str(topic_row["topic_name"])
                st.session_state["quiz_result"] = None
                for q in quiz_items:
                    st.session_state["generated_quiz_history"].insert(
                        0,
                        {
                            "topic_id": int(chosen_topic_id),
                            "topic_name": str(topic_row["topic_name"]),
                            "subject": str(topic_row["subject"]),
                            **q,
                        },
                    )
                st.success(f"Ready! Answer all {len(quiz_items)} questions below.")
            except MissingAPIKeyError as exc:
                st.warning(str(exc), icon="🔑")
            except QuizGenerationError as exc:
                st.error(str(exc))

        if act2.button("🔍 Preview Retrieved Chunks", width="stretch"):
            preview_chunks = retrieve_relevant_chunks(
                notes_text=str(topic_row["notes_text"]),
                query=f"{topic_row['topic_name']} {focus_subtopic}",
                top_k=4,
            )
            st.session_state["active_quiz_chunks"] = preview_chunks
            if not preview_chunks:
                st.warning("No note chunks found for this topic yet.")

        if st.session_state["active_quiz_chunks"]:
            with st.expander(f"📄 Retrieved TF-IDF Context Chunks ({len(st.session_state['active_quiz_chunks'])})", expanded=False):
                for idx, ch in enumerate(st.session_state["active_quiz_chunks"], 1):
                    st.markdown(f"**Chunk {idx}** *(cosine similarity: `{ch['score']:.3f}`)*")
                    st.markdown(f"<div class='source-box'>{html.escape(str(ch['text']))}</div>", unsafe_allow_html=True)
                    st.write("")

        # Active Quiz Form (index=None so Option A is never pre-selected; requires all 5 answers!)
        if (
            st.session_state["active_quiz"]
            and st.session_state["active_quiz_topic_id"] == int(chosen_topic_id)
        ):
            quiz_items = st.session_state["active_quiz"]
            st.markdown(f"##### ⚡ Live Quiz: **{st.session_state['active_quiz_topic_name']}**")

            with st.form("arena_micro_quiz_form"):
                user_choices = []
                for idx, q in enumerate(quiz_items):
                    st.markdown(f"**Q{idx + 1}. {q['question']}**")
                    choice = st.radio(
                        label=f"Question {idx + 1}",
                        options=q["options"],
                        index=None,
                        key=f"arena_q_{chosen_topic_id}_{idx}",
                        label_visibility="collapsed",
                    )
                    user_choices.append(choice)
                    if idx < len(quiz_items) - 1:
                        st.divider()

                submitted_quiz = st.form_submit_button(
                    "✅ Submit All Answers & Lock In Proof-of-Work",
                    type="primary",
                    width="stretch",
                )

            if submitted_quiz:
                missing_qs = [f"Q{i + 1}" for i, c in enumerate(user_choices) if c is None]
                if missing_qs:
                    st.warning(
                        f"⚠️ Please answer every question before submitting! Still unanswered: **{', '.join(missing_qs)}**.",
                    )
                else:
                    attempts_payload = []
                    num_correct = 0
                    for q, chosen in zip(quiz_items, user_choices):
                        correct_text = q["options"][q["correct_index"]]
                        is_corr = chosen == correct_text
                        if is_corr:
                            num_correct += 1
                        attempts_payload.append(
                            {
                                "question": q["question"],
                                "user_answer": chosen,
                                "correct_answer": correct_text,
                                "is_correct": is_corr,
                                "explanation": q["explanation"],
                                "source_chunk": q["source_chunk"],
                            }
                        )

                    total_q = len(quiz_items)
                    score_pct = (num_correct / total_q) * 100.0 if total_q else 0.0
                    passed = score_pct >= 60.0

                    record_quiz_attempts(int(chosen_topic_id), attempts_payload, username=active_username)
                    record_study_session(
                        topic_id=int(chosen_topic_id),
                        duration_minutes=int(study_minutes),
                        passed_quiz=passed,
                        username=active_username,
                    )
                    if passed:
                        update_topic_practice_stats(
                            topic_id=int(chosen_topic_id),
                            added_seen=total_q,
                            added_correct=num_correct,
                        )
                        st.session_state["celebrate_pass"] = True

                    st.session_state["quiz_result"] = {
                        "topic_name": str(topic_row["topic_name"]),
                        "score_pct": score_pct,
                        "num_correct": num_correct,
                        "total_q": total_q,
                        "passed": passed,
                        "study_minutes": int(study_minutes),
                        "attempts": attempts_payload,
                    }
                    st.rerun()

        # Quiz Outcome Banner & Explanations
        if st.session_state["quiz_result"]:
            res = st.session_state["quiz_result"]
            if res["passed"]:
                st.markdown(
                    f"""
                    <div class="celebrate-banner">
                        <div class="celebrate-title">🎉 Proof-of-Work Passed! Streak &amp; Mastery Updated!</div>
                        <div>
                            You scored <b>{res['num_correct']}/{res['total_q']} ({res['score_pct']:.0f}%)</b> on
                            <b>{html.escape(res['topic_name'])}</b> and locked in <b>{res['study_minutes']} study minutes</b>.
                            Your predicted recall and daily streak are now refreshed!
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    f"Score: **{res['num_correct']}/{res['total_q']} ({res['score_pct']:.0f}%)** — "
                    f"Logged {res['study_minutes']} study mins, but you need **≥ 60%** to pass Proof-of-Work. "
                    "Review the explanations below and try again!",
                )

            with st.expander("📖 Review Explanations & Supporting Source Chunks", expanded=True):
                for idx, att in enumerate(res["attempts"], 1):
                    icon = "✅" if att["is_correct"] else "❌"
                    st.markdown(f"**{icon} Q{idx}: {att['question']}**")
                    st.markdown(f"- Your answer: `{att['user_answer']}` · Correct: `{att['correct_answer']}`")
                    st.markdown(f"- *Why:* {att['explanation']}")
                    st.markdown(
                        f"<div class='source-box'><b>Source Chunk:</b> {html.escape(str(att['source_chunk']))}</div>",
                        unsafe_allow_html=True,
                    )
                    st.write("")


# ===========================================================================
# TAB 3: 📚 MY NOTES & PDFS
# ===========================================================================
with tab_notes:
    if st.session_state["last_saved_topic_msg"]:
        st.success(st.session_state["last_saved_topic_msg"])
        st.session_state["last_saved_topic_msg"] = ""

    st.markdown(f"#### ➕ Add a New Topic for `{active_username}` (Upload PDF or Paste Notes)")
    with st.form("add_topic_clean_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([1.2, 1.5, 1.0])
        new_subject = c1.text_input("Subject", placeholder="e.g., Machine Learning")
        new_topic_name = c2.text_input("Topic Name", placeholder="e.g., Support Vector Machines")
        new_exam_date = c3.date_input(
            "Exam / Quiz Date",
            value=date.today() + timedelta(days=14),
            min_value=date.today(),
            help="Pick any upcoming exam or quiz date — even today, tomorrow, or next week.",
        )

        uploaded_pdf = st.file_uploader("Upload Lecture PDF (optional)", type=["pdf"])
        pasted_notes = st.text_area(
            "Or Paste Raw Lecture Notes",
            height=150,
            placeholder="Paste key definitions, equations, lecture takeaways, or exam traps...",
        )
        save_topic_btn = st.form_submit_button("💾 Save Topic", type="primary", width="stretch")

        if save_topic_btn:
            extracted_notes = pasted_notes.strip()
            pdf_error = False
            if uploaded_pdf is not None:
                try:
                    pdf_text = extract_text_from_pdf(uploaded_pdf.read())
                    extracted_notes = f"{extracted_notes}\n\n{pdf_text}".strip() if extracted_notes else pdf_text
                except Exception as exc:
                    st.error(f"Could not extract text from PDF: {exc}")
                    pdf_error = True

            if not pdf_error:
                if not new_subject.strip() or not new_topic_name.strip():
                    st.error("Please enter both a **Subject** and a **Topic Name**.")
                elif len(extracted_notes) < 20:
                    st.error("Please upload a readable PDF or paste at least a short paragraph of notes (20+ chars).")
                else:
                    new_id = add_topic(
                        subject=new_subject,
                        topic_name=new_topic_name,
                        exam_date=new_exam_date.isoformat(),
                        notes_text=extracted_notes,
                        username=active_username,
                    )
                    st.session_state["selected_topic_id"] = int(new_id)
                    st.session_state["arena_topic_selector"] = int(new_id)
                    st.session_state["last_saved_topic_msg"] = (
                        f"✅ Saved '{new_topic_name.strip()}'! Switch to **Tab 2 (⚡ Study & Quiz Arena)** to generate a quiz."
                    )
                    st.rerun()

    st.divider()
    st.markdown(f"#### 📂 Saved Coursework Library ({len(topics_df)} Topics for `{active_username}`)")

    if topics_df.empty:
        st.caption("No saved topics yet. Add one above or load demo coursework from the sidebar!")
    else:
        risk_lookup = at_risk_df.set_index("id") if not at_risk_df.empty else None
        for _, trow in topics_df.iloc[::-1].iterrows():
            tid = int(trow["id"])
            if risk_lookup is not None and tid in risk_lookup.index:
                status_icon = "✅" if bool(risk_lookup.loc[tid, "is_completed_effective"]) else "🚀"
                recall_str = f"{risk_lookup.loc[tid, 'predicted_recall_pct']:.1f}% recall"
            else:
                status_icon, recall_str = "🚀", "New"
            notes_len = len(str(trow["notes_text"] or ""))
            header_label = (
                f"{status_icon} {trow['topic_name']}  ·  {trow['subject']}  ·  "
                f"Exam {trow['exam_date']}  ·  {recall_str}  ·  {notes_len:,} chars"
            )
            with st.expander(header_label, expanded=False):
                edited = st.text_area(
                    "Lecture Notes",
                    value=str(trow["notes_text"]),
                    height=150,
                    key=f"lib_notes_{tid}",
                )
                extra_pdf = st.file_uploader("Append PDF to notes", type=["pdf"], key=f"lib_pdf_{tid}")
                lb1, lb2 = st.columns([1.2, 1.0])
                if lb1.button("💾 Update Notes", key=f"lib_save_{tid}", width="stretch"):
                    updated_text = edited.strip()
                    if extra_pdf is not None:
                        pdf_extra = extract_text_from_pdf(extra_pdf.read())
                        updated_text = f"{updated_text}\n\n{pdf_extra}".strip()
                    update_topic_notes(tid, updated_text)
                    st.session_state["last_saved_topic_msg"] = f"✅ Updated notes for '{trow['topic_name']}'!"
                    st.rerun()
                if lb2.button("⚡ Load in Study Arena →", key=f"lib_go_{tid}", type="primary", width="stretch"):
                    st.session_state["selected_topic_id"] = tid
                    st.session_state["arena_topic_selector"] = tid
                    st.session_state["last_saved_topic_msg"] = (
                        f"⚡ Loaded '{trow['topic_name']}'! Switch to **Tab 2 (⚡ Study & Quiz Arena)** to quiz yourself."
                    )
                    st.rerun()


# ===========================================================================
# TAB 4: 📊 ANALYTICS & RAG AUDIT
# ===========================================================================
with tab_analytics:
    st.markdown(f"### 📈 Part 1: Study Analytics & Forgetting-Curve Insights (`{active_username}`)")

    if topics_df.empty:
        st.info("Load Demo Coursework Data in the sidebar or log a study session to view charts and SQL insights.")
    else:
        ch1, ch2 = st.columns(2, gap="medium")

        # Chart 1: Daily Study Minutes (Last 14 Days)
        with ch1:
            st.markdown("##### Daily Study Minutes (Last 14 Days)")
            daily_df = build_daily_study_series(sessions_df, days=14)
            fig1, ax1 = plt.subplots(figsize=(7.0, 3.8))
            bar_cols = [
                PRIMARY_GREEN if (m >= 30 and p >= 1) else INFO_BLUE
                for m, p in zip(daily_df["duration_minutes"], daily_df["passed_quizzes"])
            ]
            x_labels = [d[5:] for d in daily_df["date"]]
            ax1.bar(x_labels, daily_df["duration_minutes"], color=bar_cols, edgecolor="white")
            ax1.axhline(30, color=FLAME_ORANGE, linestyle="--", linewidth=1.8, label="Base Streak (30m)")
            ax1.axhline(180, color=HIGH_RISK_CORAL, linestyle=":", linewidth=1.8, label="Full Goal (180m)")
            ax1.set_ylabel("Minutes Studied")
            ax1.set_xlabel("Date (MM-DD)")
            ax1.tick_params(axis="x", rotation=45)
            ax1.set_title("Green = Base Streak Locked In (≥30m + Quiz)", fontsize=10)
            ax1.legend(loc="upper left", fontsize=8.5)
            ax1.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        # Chart 2: Topic-Level Accuracy
        with ch2:
            st.markdown("##### Topic-Level Mastery Accuracy (%)")
            acc_df = at_risk_df.sort_values("history_accuracy_pct", ascending=True)
            fig2, ax2 = plt.subplots(figsize=(7.0, 3.8))
            acc_cols = [get_risk_color(a) for a in acc_df["history_accuracy_pct"]]
            bars = ax2.barh(acc_df["topic_name"], acc_df["history_accuracy_pct"], color=acc_cols, edgecolor="white")
            for bar, val in zip(bars, acc_df["history_accuracy_pct"]):
                ax2.text(
                    min(val + 1.5, 96),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
            ax2.set_xlim(0, 108)
            ax2.set_xlabel("Historical Accuracy (%)")
            ax2.set_title("Accuracy Across Tracked Coursework Topics", fontsize=10)
            ax2.grid(axis="x", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        # Chart 3: Simulated 60-Day Forgetting Curve
        st.markdown("##### 📉 Simulated 60-Day Forgetting Curve (`forgetting_model.pkl`)")
        sim_topic_name = st.selectbox("Select Topic to Project Memory Decay", at_risk_df["topic_name"].tolist())
        sim_row = at_risk_df[at_risk_df["topic_name"] == sim_topic_name].iloc[0]
        sim_curve = simulate_forgetting_curve(
            history_seen=int(sim_row["history_seen"]),
            history_correct=int(sim_row["history_correct"]),
            max_days=60,
        )

        fig3, ax3 = plt.subplots(figsize=(11, 3.6))
        ax3.axhspan(0, 60, color="#FEE2E2", alpha=0.45, label="Red Zone (<60%: High Risk)")
        ax3.axhspan(60, 80, color="#FEF3C7", alpha=0.45, label="Amber Zone (60–80%: Review Soon)")
        ax3.axhspan(80, 100, color="#DCFCE7", alpha=0.45, label="Green Zone (>80%: Strong)")
        ax3.plot(sim_curve["delta_days"], sim_curve["predicted_recall_pct"], color="#1D4ED8", linewidth=2.6, label="Predicted Recall")

        curr_d = min(float(sim_row["delta_days"]), 60.0)
        curr_p = float(sim_row["predicted_recall_pct"])
        ax3.scatter([curr_d], [curr_p], color=HIGH_RISK_CORAL, s=95, zorder=5, label=f"Today ({sim_row['delta_days']:.1f}d → {curr_p:.1f}%)")
        ax3.axvline(curr_d, color=HIGH_RISK_CORAL, linestyle="--", alpha=0.6)

        ax3.set_xlim(0, 60)
        ax3.set_ylim(max(0, min(sim_curve["predicted_recall_pct"].min() - 10, 40)), 100)
        ax3.set_xlabel("Days Since Last Practice (delta_days)")
        ax3.set_ylabel("Predicted Recall (%)")
        ax3.set_title(
            f"Projected Memory Decay for '{sim_topic_name}' "
            f"(history_seen={int(sim_row['history_seen'])}, history_correct={int(sim_row['history_correct'])})"
        )
        ax3.legend(loc="lower left", ncol=2, fontsize=8.5, frameon=True)
        ax3.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

        with st.expander("🗄️ Multi-Table SQL Insights Summary (SQLite Join)", expanded=False):
            st.dataframe(get_topic_sql_insights(username=active_username), width="stretch", hide_index=True)

    st.divider()

    # -----------------------------------------------------------------------
    # Part 2: RAG Quality Evaluation (DS Portfolio Feature)
    # -----------------------------------------------------------------------
    st.markdown("### 🧪 Part 2: RAG Quality & Hallucination Audit")
    st.caption(
        "Human-in-the-loop LLM evaluation: inspect generated questions side-by-side with their "
        "retrieved TF-IDF source chunk and track Groundedness % vs. Hallucination Rate % in SQLite."
    )

    eval_summary = get_rag_evaluation_summary(username=active_username)
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Audited Questions", f"{eval_summary['total']}")
    e2.metric("Groundedness %", f"{eval_summary['grounded_pct']:.1f}%")
    e3.metric("Hallucination Rate %", f"{eval_summary['hallucination_pct']:.1f}%")
    e4.metric(
        "Accurate / Good Difficulty",
        f"{eval_summary['accurate_pct']:.0f}% / {eval_summary['good_difficulty_pct']:.0f}%",
    )

    # Candidate questions from live session quizzes + SQLite quiz_attempts
    candidates = []
    for item in st.session_state["generated_quiz_history"]:
        candidates.append(
            {
                "source_type": "Live AI Quiz",
                "topic_id": item["topic_id"],
                "topic_name": item["topic_name"],
                "question": item["question"],
                "correct_answer": item["options"][item["correct_index"]],
                "explanation": item.get("explanation", ""),
                "source_chunk": item.get("source_chunk", ""),
            }
        )

    attempts_df = get_quiz_attempts(username=active_username)
    if not attempts_df.empty and not topics_df.empty:
        notes_lookup = dict(zip(topics_df["id"], topics_df["notes_text"]))
        seen_q = {c["question"] for c in candidates}
        for _, row in attempts_df.head(20).iterrows():
            if row["question"] in seen_q:
                continue
            seen_q.add(row["question"])
            chunks = retrieve_relevant_chunks(
                notes_text=str(notes_lookup.get(int(row["topic_id"]), "")),
                query=str(row["question"]),
                top_k=1,
            )
            best_chunk = chunks[0]["text"] if chunks else "No lecture notes stored for this topic."
            candidates.append(
                {
                    "source_type": "Logged Attempt",
                    "topic_id": int(row["topic_id"]),
                    "topic_name": str(row["topic_name"]),
                    "question": str(row["question"]),
                    "correct_answer": str(row["correct_answer"]),
                    "explanation": "Top TF-IDF matching chunk retrieved from topic notes.",
                    "source_chunk": best_chunk,
                }
            )

    if not candidates:
        st.info("Generate a quiz in Tab 2 or load demo coursework to audit RAG quality.")
    else:
        cand_labels = [f"[{c['source_type']}] {c['topic_name']} — {c['question'][:78]}" for c in candidates]
        chosen_idx = st.selectbox("Select Question to Grade", range(len(candidates)), format_func=lambda i: cand_labels[i])
        cand = candidates[chosen_idx]

        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            st.markdown("##### 🤖 Generated Quiz Question")
            st.markdown(f"**Topic:** {cand['topic_name']}")
            st.markdown(f"**Question:** {cand['question']}")
            st.markdown(f"**Correct Answer:** `{cand['correct_answer']}`")
            if cand["explanation"]:
                st.caption(f"Explanation: {cand['explanation']}")
        with right_col:
            st.markdown("##### 📄 Retrieved Source Chunk")
            st.markdown(f"<div class='source-box'>{html.escape(str(cand['source_chunk']))}</div>", unsafe_allow_html=True)

        with st.form("rag_eval_clean_form"):
            g1, g2, g3 = st.columns(3)
            is_grounded = g1.checkbox("Grounded in Notes?", value=True)
            is_accurate = g2.checkbox("Factually Accurate?", value=True)
            is_good_diff = g3.checkbox("Good Difficulty?", value=True)
            eval_notes = st.text_input("Reviewer Notes (optional)", placeholder="e.g., Directly supported by chunk 2.")
            if st.form_submit_button("💾 Save RAG Evaluation", type="primary"):
                save_rag_evaluation(
                    topic_id=int(cand["topic_id"]),
                    question=cand["question"],
                    grounded_in_notes=is_grounded,
                    accurate=is_accurate,
                    good_difficulty=is_good_diff,
                    notes=eval_notes,
                    username=active_username,
                )
                st.success("Saved evaluation to `rag_evaluations`!")
                st.rerun()

    eval_df = get_rag_evaluations(username=active_username)
    if not eval_df.empty:
        with st.expander(f"📋 View Saved RAG Audit Log ({len(eval_df)} entries)", expanded=False):
            st.dataframe(
                eval_df[
                    ["topic_name", "question", "grounded_in_notes", "accurate", "good_difficulty", "notes", "created_at"]
                ].rename(
                    columns={
                        "topic_name": "Topic",
                        "question": "Question",
                        "grounded_in_notes": "Grounded",
                        "accurate": "Accurate",
                        "good_difficulty": "Good Difficulty",
                        "notes": "Audit Notes",
                        "created_at": "Logged At (UTC)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
