"""SQLite relational database layer for the Phase 2 Study-Streak & Spaced-Repetition App.

Supports lightweight multi-user profiles (`username`) and per-topic completion tracking
(`is_completed` + `manual_reopened`) with automatic non-destructive schema migration.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import pandas as pd

from src.config import STUDY_DB_PATH

DEFAULT_USERNAME = "demo"


def normalize_username(username: Optional[str]) -> str:
    """Clean and normalize a profile username, defaulting to `'demo'`."""
    cleaned = (username or "").strip().lower()
    cleaned = "".join(ch for ch in cleaned if ch.isalnum() or ch in ("_", "-", "."))
    return cleaned or DEFAULT_USERNAME


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def get_connection(db_path: Path = STUDY_DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with Row factory and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _existing_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(r["name"]) for r in rows}


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Safely migrate existing SQLite databases by adding missing columns & indexes."""
    for table in ("topics", "study_sessions", "quiz_attempts", "rag_evaluations"):
        cols = _existing_columns(conn, table)
        if "username" not in cols:
            conn.execute(
                f"ALTER TABLE {table} ADD COLUMN username TEXT NOT NULL DEFAULT '{DEFAULT_USERNAME}';"
            )

    topic_cols = _existing_columns(conn, "topics")
    if "is_completed" not in topic_cols:
        conn.execute("ALTER TABLE topics ADD COLUMN is_completed INTEGER NOT NULL DEFAULT 0;")
    if "manual_reopened" not in topic_cols:
        conn.execute("ALTER TABLE topics ADD COLUMN manual_reopened INTEGER NOT NULL DEFAULT 0;")

    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_topics_username ON topics(username);
        CREATE INDEX IF NOT EXISTS idx_sessions_username ON study_sessions(username);
        CREATE INDEX IF NOT EXISTS idx_attempts_username ON quiz_attempts(username);
        CREATE INDEX IF NOT EXISTS idx_evals_username ON rag_evaluations(username);
        """
    )


def init_db(db_path: Path = STUDY_DB_PATH) -> None:
    """Create the 4 relational tables if needed and apply graceful migrations."""
    with get_connection(db_path) as conn:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL DEFAULT '{DEFAULT_USERNAME}',
                subject TEXT NOT NULL,
                topic_name TEXT NOT NULL,
                exam_date TEXT NOT NULL,
                notes_text TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                history_seen INTEGER NOT NULL DEFAULT 0,
                history_correct INTEGER NOT NULL DEFAULT 0,
                last_practiced_at TEXT,
                is_completed INTEGER NOT NULL DEFAULT 0,
                manual_reopened INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS study_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL DEFAULT '{DEFAULT_USERNAME}',
                topic_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                duration_minutes INTEGER NOT NULL,
                passed_quiz INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL DEFAULT '{DEFAULT_USERNAME}',
                topic_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                user_answer TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS rag_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL DEFAULT '{DEFAULT_USERNAME}',
                topic_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                grounded_in_notes INTEGER NOT NULL,
                accurate INTEGER NOT NULL,
                good_difficulty INTEGER NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
            );
            """
        )
        _migrate_schema(conn)


def reset_db(
    username: Optional[str] = None,
    db_path: Path = STUDY_DB_PATH,
) -> None:
    """Clear rows for a specific user (or all users if `username is None`)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if username is None:
            conn.executescript(
                """
                DELETE FROM rag_evaluations;
                DELETE FROM quiz_attempts;
                DELETE FROM study_sessions;
                DELETE FROM topics;
                DELETE FROM sqlite_sequence;
                """
            )
        else:
            user = normalize_username(username)
            conn.execute("DELETE FROM rag_evaluations WHERE username = ?", (user,))
            conn.execute("DELETE FROM quiz_attempts WHERE username = ?", (user,))
            conn.execute("DELETE FROM study_sessions WHERE username = ?", (user,))
            conn.execute("DELETE FROM topics WHERE username = ?", (user,))


def get_existing_usernames(db_path: Path = STUDY_DB_PATH) -> List[str]:
    """Return sorted list of distinct usernames currently stored in the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT username FROM topics
            UNION
            SELECT DISTINCT username FROM study_sessions
            ORDER BY username ASC
            """
        ).fetchall()
        return [str(r["username"]) for r in rows]


# ---------------------------------------------------------------------------
# Topics CRUD & Completion Toggles
# ---------------------------------------------------------------------------

def add_topic(
    subject: str,
    topic_name: str,
    exam_date: str,
    notes_text: str,
    history_seen: int = 0,
    history_correct: int = 0,
    last_practiced_at: Optional[str] = None,
    username: str = DEFAULT_USERNAME,
    is_completed: int = 0,
    db_path: Path = STUDY_DB_PATH,
) -> int:
    """Insert a new coursework topic for `username` and return its ID."""
    init_db(db_path)
    user = normalize_username(username)
    now_iso = _utc_now_iso()
    practiced = last_practiced_at or now_iso
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO topics (
                username, subject, topic_name, exam_date, notes_text,
                created_at, history_seen, history_correct, last_practiced_at,
                is_completed, manual_reopened
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                user,
                subject.strip(),
                topic_name.strip(),
                exam_date,
                notes_text.strip(),
                now_iso,
                max(int(history_seen), 0),
                max(int(history_correct), 0),
                practiced,
                1 if is_completed else 0,
            ),
        )
        return int(cursor.lastrowid)


def set_topic_completed(
    topic_id: int,
    completed: bool,
    db_path: Path = STUDY_DB_PATH,
) -> None:
    """Explicitly mark a topic Completed (`is_completed=1`) or Reopen it to In Progress."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if completed:
            conn.execute(
                "UPDATE topics SET is_completed = 1, manual_reopened = 0 WHERE id = ?",
                (int(topic_id),),
            )
        else:
            conn.execute(
                "UPDATE topics SET is_completed = 0, manual_reopened = 1 WHERE id = ?",
                (int(topic_id),),
            )


def update_topic_notes(
    topic_id: int,
    notes_text: str,
    db_path: Path = STUDY_DB_PATH,
) -> None:
    """Update lecture notes for an existing topic."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE topics SET notes_text = ? WHERE id = ?",
            (notes_text.strip(), int(topic_id)),
        )


def update_topic_practice_stats(
    topic_id: int,
    added_seen: int,
    added_correct: int,
    practiced_at: Optional[str] = None,
    db_path: Path = STUDY_DB_PATH,
) -> None:
    """Increment cumulative seen/correct counts, refresh timestamp, and clear manual_reopened."""
    init_db(db_path)
    practiced = practiced_at or _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE topics
            SET history_seen = history_seen + ?,
                history_correct = history_correct + ?,
                last_practiced_at = ?,
                manual_reopened = 0
            WHERE id = ?
            """,
            (int(added_seen), int(added_correct), practiced, int(topic_id)),
        )


def get_all_topics(
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> pd.DataFrame:
    """Return all topics belonging to `username` as a pandas DataFrame."""
    init_db(db_path)
    user = normalize_username(username)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM topics WHERE username = ? ORDER BY id ASC",
            conn,
            params=(user,),
        )


def get_topic(topic_id: int, db_path: Path = STUDY_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a single topic dictionary by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM topics WHERE id = ?", (int(topic_id),)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Study Sessions & Quiz Attempts
# ---------------------------------------------------------------------------

def record_study_session(
    topic_id: int,
    duration_minutes: int,
    passed_quiz: bool,
    session_date: Optional[str] = None,
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> int:
    """Log a study session block into `study_sessions` for `username`."""
    init_db(db_path)
    user = normalize_username(username)
    day_str = session_date or date.today().isoformat()
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO study_sessions (username, topic_id, date, duration_minutes, passed_quiz, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user, int(topic_id), day_str, int(duration_minutes), int(bool(passed_quiz)), now_iso),
        )
        return int(cursor.lastrowid)


def record_quiz_attempts(
    topic_id: int,
    attempts: List[Dict[str, Any]],
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> None:
    """Insert a batch of answered quiz questions into `quiz_attempts` for `username`."""
    init_db(db_path)
    user = normalize_username(username)
    now_iso = _utc_now_iso()
    rows = [
        (
            user,
            int(topic_id),
            str(a["question"]),
            str(a["user_answer"]),
            str(a["correct_answer"]),
            int(bool(a["is_correct"])),
            now_iso,
        )
        for a in attempts
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO quiz_attempts (
                username, topic_id, question, user_answer, correct_answer, is_correct, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def get_study_sessions(
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> pd.DataFrame:
    """Return all study sessions for `username` joined with topic names."""
    init_db(db_path)
    user = normalize_username(username)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT s.*, t.subject, t.topic_name
            FROM study_sessions s
            JOIN topics t ON s.topic_id = t.id
            WHERE s.username = ?
            ORDER BY s.date DESC, s.id DESC
            """,
            conn,
            params=(user,),
        )


def get_quiz_attempts(
    topic_id: Optional[int] = None,
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> pd.DataFrame:
    """Return quiz attempts for `username` joined with topic names."""
    init_db(db_path)
    user = normalize_username(username)
    with get_connection(db_path) as conn:
        if topic_id is not None:
            return pd.read_sql_query(
                """
                SELECT q.*, t.subject, t.topic_name
                FROM quiz_attempts q
                JOIN topics t ON q.topic_id = t.id
                WHERE q.username = ? AND q.topic_id = ?
                ORDER BY q.id DESC
                """,
                conn,
                params=(user, int(topic_id)),
            )
        return pd.read_sql_query(
            """
            SELECT q.*, t.subject, t.topic_name
            FROM quiz_attempts q
            JOIN topics t ON q.topic_id = t.id
            WHERE q.username = ?
            ORDER BY q.id DESC
            """,
            conn,
            params=(user,),
        )


# ---------------------------------------------------------------------------
# RAG Quality Evaluations
# ---------------------------------------------------------------------------

def save_rag_evaluation(
    topic_id: int,
    question: str,
    grounded_in_notes: bool,
    accurate: bool,
    good_difficulty: bool,
    notes: str = "",
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> int:
    """Save a manual RAG quality audit record to `rag_evaluations` for `username`."""
    init_db(db_path)
    user = normalize_username(username)
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO rag_evaluations (
                username, topic_id, question, grounded_in_notes, accurate, good_difficulty, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user,
                int(topic_id),
                question.strip(),
                int(bool(grounded_in_notes)),
                int(bool(accurate)),
                int(bool(good_difficulty)),
                notes.strip(),
                now_iso,
            ),
        )
        return int(cursor.lastrowid)


def get_rag_evaluations(
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> pd.DataFrame:
    """Return all saved RAG evaluation rows for `username` joined with topic metadata."""
    init_db(db_path)
    user = normalize_username(username)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT e.*, t.subject, t.topic_name
            FROM rag_evaluations e
            JOIN topics t ON e.topic_id = t.id
            WHERE e.username = ?
            ORDER BY e.id DESC
            """,
            conn,
            params=(user,),
        )


def get_rag_evaluation_summary(
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> Dict[str, float]:
    """Compute overall Groundedness %, Hallucination Rate %, Accuracy %, and Difficulty %."""
    df = get_rag_evaluations(username=username, db_path=db_path)
    if df.empty:
        return {
            "total": 0,
            "grounded_pct": 0.0,
            "hallucination_pct": 0.0,
            "accurate_pct": 0.0,
            "good_difficulty_pct": 0.0,
        }
    grounded_pct = float(df["grounded_in_notes"].mean() * 100.0)
    return {
        "total": int(len(df)),
        "grounded_pct": round(grounded_pct, 1),
        "hallucination_pct": round(100.0 - grounded_pct, 1),
        "accurate_pct": round(float(df["accurate"].mean() * 100.0), 1),
        "good_difficulty_pct": round(float(df["good_difficulty"].mean() * 100.0), 1),
    }


def get_topic_sql_insights(
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> pd.DataFrame:
    """Run an aggregated SQL query joining topics, study_sessions, and quiz_attempts for `username`."""
    init_db(db_path)
    user = normalize_username(username)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                t.id,
                t.subject,
                t.topic_name,
                t.exam_date,
                t.is_completed,
                t.history_seen,
                t.history_correct,
                ROUND(CASE WHEN t.history_seen > 0 THEN 100.0 * t.history_correct / t.history_seen ELSE 0 END, 1) AS historical_accuracy_pct,
                COALESCE(ss.total_minutes, 0) AS total_study_minutes,
                COALESCE(ss.sessions_count, 0) AS total_sessions,
                COALESCE(ss.passed_sessions, 0) AS passed_sessions,
                COALESCE(qa.quiz_questions, 0) AS logged_quiz_questions,
                ROUND(COALESCE(qa.quiz_accuracy_pct, 0.0), 1) AS quiz_accuracy_pct
            FROM topics t
            LEFT JOIN (
                SELECT
                    topic_id,
                    SUM(duration_minutes) AS total_minutes,
                    COUNT(*) AS sessions_count,
                    SUM(passed_quiz) AS passed_sessions
                FROM study_sessions
                WHERE username = ?
                GROUP BY topic_id
            ) ss ON t.id = ss.topic_id
            LEFT JOIN (
                SELECT
                    topic_id,
                    COUNT(*) AS quiz_questions,
                    100.0 * AVG(is_correct) AS quiz_accuracy_pct
                FROM quiz_attempts
                WHERE username = ?
                GROUP BY topic_id
            ) qa ON t.id = qa.topic_id
            WHERE t.username = ?
            ORDER BY historical_accuracy_pct ASC
            """,
            conn,
            params=(user, user, user),
        )


# ---------------------------------------------------------------------------
# Realistic College Data Science Demo Coursework Seeder (Per-User)
# ---------------------------------------------------------------------------

DEMO_TOPICS = [
    {
        "subject": "Linear Algebra",
        "topic_name": "Matrix Eigenvalues",
        "exam_offset_days": 48,
        "history_seen": 25,
        "history_correct": 10,
        "days_ago": 21.0,
        "is_completed": 0,
        "notes_text": (
            "Eigenvalues and Eigenvectors form the foundation of Principal Component Analysis (PCA) and spectral methods. "
            "For a square matrix A of size n x n, a non-zero vector v is an eigenvector if A v = lambda v, where the scalar "
            "lambda is the corresponding eigenvalue. Intuitively, multiplying A by v only stretches or flips v without changing its direction.\n\n"
            "To compute eigenvalues, rearrange the equation into (A - lambda I) v = 0. Because v must be non-zero, the matrix "
            "(A - lambda I) must be singular, meaning its determinant equals zero: det(A - lambda I) = 0. This polynomial equation "
            "is called the characteristic equation, and its roots are the eigenvalues of A.\n\n"
            "Key properties for exams: (1) The sum of all eigenvalues equals the trace of A (sum of diagonal entries). "
            "(2) The product of all eigenvalues equals the determinant of A; therefore A is invertible if and only if 0 is NOT an eigenvalue. "
            "(3) Real symmetric matrices (A = A^T), such as covariance matrices in Data Science, always have real eigenvalues and orthogonal "
            "eigenvectors, enabling eigendecomposition A = Q Lambda Q^T."
        ),
    },
    {
        "subject": "Probability & Statistics",
        "topic_name": "Bayes Theorem",
        "exam_offset_days": 52,
        "history_seen": 20,
        "history_correct": 10,
        "days_ago": 14.0,
        "is_completed": 0,
        "notes_text": (
            "Bayes' Theorem describes how to update our belief about a hypothesis H after observing new evidence E. "
            "The formula is P(H | E) = [P(E | H) * P(H)] / P(E). Here, P(H) is the prior probability before seeing the evidence, "
            "P(E | H) is the likelihood of observing the evidence assuming the hypothesis is true, P(E) is the marginal likelihood "
            "(or normalizing constant), and P(H | E) is the posterior probability.\n\n"
            "Using the Law of Total Probability, the denominator P(E) can be expanded as P(E | H)P(H) + P(E | not H)P(not H). "
            "A classic exam pitfall is the base-rate fallacy: even if a medical test has 99% sensitivity and 95% specificity, "
            "when a disease has a very low prevalence (e.g., 0.1% prior), most positive test results are actually false positives.\n\n"
            "In Machine Learning, Naive Bayes classifiers apply Bayes' Theorem with the conditional independence assumption: "
            "features are assumed independent given the class label. Laplace smoothing (adding alpha = 1 to counts) prevents "
            "zero-probability issues when a word or feature never appeared with a given class during training."
        ),
    },
    {
        "subject": "Machine Learning",
        "topic_name": "Gradient Descent",
        "exam_offset_days": 55,
        "history_seen": 15,
        "history_correct": 10,
        "days_ago": 5.0,
        "is_completed": 0,
        "notes_text": (
            "Gradient Descent is an iterative first-order optimization algorithm used to minimize a differentiable loss function J(theta). "
            "At each step, model parameters are updated in the opposite direction of the gradient: theta := theta - eta * grad J(theta), "
            "where eta is the learning rate.\n\n"
            "Choosing the learning rate eta is critical: if eta is too small, convergence is painfully slow; if eta is too large, "
            "the updates overshoot the minimum and the loss can diverge. Feature scaling (standardization) makes the loss contours "
            "more spherical so gradient descent converges much faster without zig-zagging.\n\n"
            "Three main variants appear in coursework: (1) Batch Gradient Descent computes the exact gradient over the entire dataset "
            "per step (stable but slow for big data). (2) Stochastic Gradient Descent (SGD) updates using a single random example "
            "(fast and noisy, helping escape shallow local minima). (3) Mini-Batch Gradient Descent uses small batches (e.g., 32–256 rows), "
            "balancing vectorization speed and gradient stability. Momentum and Adam add exponentially decaying moving averages of past gradients."
        ),
    },
    {
        "subject": "Algorithms & CS",
        "topic_name": "Python Recursion",
        "exam_offset_days": 60,
        "history_seen": 12,
        "history_correct": 9,
        "days_ago": 2.0,
        "is_completed": 0,
        "notes_text": (
            "Recursion is a problem-solving technique where a function calls itself on smaller subproblems until it reaches a base case. "
            "Every valid recursive function requires two parts: (1) a base case that terminates recursion directly without further calls, "
            "and (2) a recursive case that reduces the input size so every call progresses toward the base case.\n\n"
            "Each recursive call pushes a new stack frame onto Python's call stack, consuming O(depth) memory. If a base case is missing "
            "or unreachable, Python raises a RecursionError once the default recursion limit (~1,000 frames) is exceeded. "
            "Python does NOT perform tail-call optimization (TCO), so very deep linear recursion should often be rewritten iteratively.\n\n"
            "A naive recursive Fibonacci function fib(n) = fib(n-1) + fib(n-2) has exponential time complexity O(2^n) because it recomputes "
            "overlapping subproblems repeatedly. Adding memoization (e.g., via Python's @functools.lru_cache decorator) caches results "
            "and reduces the time complexity from O(2^n) down to linear O(n)."
        ),
    },
    {
        "subject": "Databases",
        "topic_name": "SQL Joins",
        "exam_offset_days": 65,
        "history_seen": 20,
        "history_correct": 19,
        "days_ago": 0.5,
        "is_completed": 1,
        "notes_text": (
            "SQL JOIN clauses combine rows from two or more relational tables based on a related key column. "
            "An INNER JOIN returns only rows that have matching keys in both tables. A LEFT JOIN (or LEFT OUTER JOIN) returns all rows "
            "from the left table along with matched rows from the right table, filling unmatched right-side columns with NULL.\n\n"
            "A RIGHT JOIN is the mirror image of LEFT JOIN, and a FULL OUTER JOIN keeps all rows from both tables with NULLs where "
            "no match exists. A CROSS JOIN produces the Cartesian product of every row in table A paired with every row in table B "
            "(N x M rows), which can explode table size if used accidentally without a join condition.\n\n"
            "Important SQL debugging rule: filtering a right-table column inside the WHERE clause (e.g., WHERE right_table.status = 'active') "
            "removes NULL rows and silently turns a LEFT JOIN into an INNER JOIN! To preserve unmatched left-table rows, place the filter "
            "inside the ON clause instead. Also watch for many-to-many joins duplicating rows and inflating SUM() or COUNT() aggregations."
        ),
    },
]


def seed_demo_coursework_data(
    force: bool = False,
    username: str = DEFAULT_USERNAME,
    db_path: Path = STUDY_DB_PATH,
) -> Dict[str, int]:
    """Seed 5 realistic College Data Science topics & histories specifically for `username`."""
    init_db(db_path)
    user = normalize_username(username)
    existing = get_all_topics(username=user, db_path=db_path)
    if not existing.empty and not force:
        return {"topics_added": 0, "sessions_added": 0, "already_seeded": 1}

    if force:
        reset_db(username=user, db_path=db_path)

    now = datetime.now(timezone.utc).replace(microsecond=0)
    today = date.today()
    topic_ids: Dict[str, int] = {}

    for item in DEMO_TOPICS:
        exam_str = (today + timedelta(days=item["exam_offset_days"])).isoformat()
        last_practiced = (now - timedelta(days=item["days_ago"])).isoformat()
        tid = add_topic(
            subject=item["subject"],
            topic_name=item["topic_name"],
            exam_date=exam_str,
            notes_text=item["notes_text"],
            history_seen=item["history_seen"],
            history_correct=item["history_correct"],
            last_practiced_at=last_practiced,
            username=user,
            is_completed=item["is_completed"],
            db_path=db_path,
        )
        topic_ids[item["topic_name"]] = tid

    # Seed realistic study sessions over the past 12 days (active 4-day Base Streak!)
    demo_sessions = [
        ("SQL Joins", 0, 45, True),
        ("Python Recursion", 0, 35, True),
        ("Python Recursion", 1, 60, True),
        ("Gradient Descent", 2, 50, True),
        ("SQL Joins", 2, 40, False),
        ("Bayes Theorem", 3, 45, True),
        ("Gradient Descent", 5, 90, True),
        ("Matrix Eigenvalues", 7, 40, False),
        ("Bayes Theorem", 8, 55, True),
        ("Python Recursion", 10, 75, True),
        ("SQL Joins", 12, 120, True),
    ]
    for tname, days_back, mins, passed in demo_sessions:
        record_study_session(
            topic_id=topic_ids[tname],
            duration_minutes=mins,
            passed_quiz=passed,
            session_date=(today - timedelta(days=days_back)).isoformat(),
            username=user,
            db_path=db_path,
        )

    demo_attempts = [
        (
            "SQL Joins",
            [
                {
                    "question": "Which join keeps all rows from the left table and fills unmatched right columns with NULL?",
                    "user_answer": "LEFT JOIN",
                    "correct_answer": "LEFT JOIN",
                    "is_correct": True,
                },
                {
                    "question": "What happens if you filter a right-table column in the WHERE clause of a LEFT JOIN?",
                    "user_answer": "It removes NULL rows and turns it into an INNER JOIN",
                    "correct_answer": "It removes NULL rows and turns it into an INNER JOIN",
                    "is_correct": True,
                },
            ],
        ),
        (
            "Matrix Eigenvalues",
            [
                {
                    "question": "What equals the product of all eigenvalues of a square matrix A?",
                    "user_answer": "The trace of A",
                    "correct_answer": "The determinant of A",
                    "is_correct": False,
                },
                {
                    "question": "When is a square matrix A guaranteed to be invertible in terms of eigenvalues?",
                    "user_answer": "When 0 is not an eigenvalue",
                    "correct_answer": "When 0 is not an eigenvalue",
                    "is_correct": True,
                },
            ],
        ),
        (
            "Bayes Theorem",
            [
                {
                    "question": "In P(H | E) = P(E | H) P(H) / P(E), what is P(H) called?",
                    "user_answer": "Prior probability",
                    "correct_answer": "Prior probability",
                    "is_correct": True,
                },
                {
                    "question": "Why does Naive Bayes use Laplace smoothing?",
                    "user_answer": "To speed up gradient descent",
                    "correct_answer": "To prevent zero probabilities for unseen features",
                    "is_correct": False,
                },
            ],
        ),
        (
            "Gradient Descent",
            [
                {
                    "question": "Why does feature scaling accelerate Gradient Descent?",
                    "user_answer": "It makes loss contours more spherical and reduces zig-zagging",
                    "correct_answer": "It makes loss contours more spherical and reduces zig-zagging",
                    "is_correct": True,
                },
            ],
        ),
        (
            "Python Recursion",
            [
                {
                    "question": "How does @functools.lru_cache improve naive recursive Fibonacci?",
                    "user_answer": "Memoization reduces time complexity from O(2^n) to O(n)",
                    "correct_answer": "Memoization reduces time complexity from O(2^n) to O(n)",
                    "is_correct": True,
                },
            ],
        ),
    ]
    for tname, attempts in demo_attempts:
        record_quiz_attempts(topic_ids[tname], attempts, username=user, db_path=db_path)

    demo_evals = [
        (
            "SQL Joins",
            "What happens if you filter a right-table column in the WHERE clause of a LEFT JOIN?",
            True,
            True,
            True,
            "Directly grounded in chunk 3 SQL debugging rule; practical exam trap.",
        ),
        (
            "Matrix Eigenvalues",
            "What equals the product of all eigenvalues of a square matrix A?",
            True,
            True,
            True,
            "Clean conceptual recall directly supported by key properties section.",
        ),
        (
            "Bayes Theorem",
            "Why does Naive Bayes use Laplace smoothing?",
            True,
            True,
            True,
            "Clear phrasing, directly supported by lecture notes.",
        ),
        (
            "Gradient Descent",
            "Which exact Python library implements AdamW with decoupled weight decay?",
            False,
            True,
            False,
            "Not mentioned in lecture notes — flagged as ungrounded hallucination!",
        ),
    ]
    for tname, q, grounded, acc, diff, note in demo_evals:
        save_rag_evaluation(
            topic_id=topic_ids[tname],
            question=q,
            grounded_in_notes=grounded,
            accurate=acc,
            good_difficulty=diff,
            notes=note,
            username=user,
            db_path=db_path,
        )

    return {
        "topics_added": len(DEMO_TOPICS),
        "sessions_added": len(demo_sessions),
        "already_seeded": 0,
    }
