# Adaptive Forgetting-Curve & College Study-Streak App (Phase 1 + Phase 2)

🔗 **Live Interactive App:** [Try StudyStreak here](https://studystreak-app.streamlit.app/?user=demo)

## The Problem

Effective exam preparation is fundamentally a **resource-allocation problem under uncertainty**:
- **Unobserved memory decay:** Recall probability drops non-linearly based on elapsed time, prior accuracy, and practice history, yet learners have no quantitative way to estimate their current retention state across a large syllabus.
- **Suboptimal revision scheduling:** Static timetables and rigid heuristic spaced-repetition rules ignore individual performance trends and hard exam deadlines, leading learners to over-review mastered topics while high-risk topics silently decay.
- **High-friction active recall:** Measuring true retention requires testing against specific course material, but manually turning dense lecture notes and PDFs into targeted practice questions is too slow to sustain.

## The Solution

**StudyStreak** turns unstructured study material into a quantitative, deadline-aware revision system:
1. **Data-driven forgetting risk:** Estimates topic-level recall probability from elapsed time and past quiz performance, ranking the syllabus by live risk instead of guesswork.
2. **Deadline-aware prioritization:** Combines predicted retention risk with exam-date countdowns and study streaks to surface the highest-impact topics to review each day.
3. **Source-grounded active recall:** Automatically generates targeted quizzes directly from uploaded notes and PDFs, feeding each quiz result back into the system to update retention estimates.

An end-to-end Data Science & ML Product project that moves from **offline forgetting-curve modeling on 12.85M Duolingo learning traces (Phase 1)** to a **working Streamlit + SQLite + Lightweight TF-IDF RAG Study-Streak Web App (Phase 2)**.

---

## Project Overview

| Phase | What It Builds | Core Tech Stack |
| :--- | :--- | :--- |
| **Phase 1: Forgetting-Curve ML Pipeline** | Memory-safe 500k sampling, EDA charts, leak-free feature engineering, strict `GroupShuffleSplit` by `user_id`, 3-model benchmark, and `models/forgetting_model.pkl` + `src/predict.py`. | `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`, Jupyter |
| **Phase 2: Study-Streak & Spaced-Repetition Web App** | 4-table SQLite database, lightweight TF-IDF + Gemini 2.5 Flash RAG quiz engine (PDF/notes upload), live forgetting-risk dashboard powered by `forgetting_model.pkl`, tiered streaks, 30-day-early syllabus countdown, SQL analytics, and RAG Hallucination/Groundedness audit lab. | `streamlit`, `sqlite3`, `pypdf`, `google-genai`, `python-dotenv`, `scikit-learn` (Python 3.14 friendly) |

---

## Quickstart

### 1. Create Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Phase 1 Pipeline (Optional — Model & Parquet Already Generated)
```bash
python -m src.run_phase1
```
Or inspect the executed walkthrough notebook:
```bash
jupyter notebook phase1_forgetting_model.ipynb
```

### 3. Configure Gemini API Key (For Phase 2 AI Quiz Generation)
Copy `.env.example` to `.env` and paste your key (or enter it directly in the Streamlit sidebar):
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key
```

### 4. Launch the Phase 2 Streamlit Web App
```bash
streamlit run app.py
```
> **First-Time Tip:** Click **"Load Demo Coursework Data"** in the left sidebar to seed 5 realistic college Data Science topics (*Matrix Eigenvalues, Bayes Theorem, Gradient Descent, Python Recursion, SQL Joins*) so all 4 tabs populate immediately!

---

## Phase 1: Exploratory Data Analysis & Model Results

### 1. Distribution of Recall Probability (`p_recall`)
Most sessions end in perfect recall (**83.77%** at `p_recall = 1.0`), with **9.12%** partial recall and **7.11%** complete misses (overall mean = **0.8954**).

![Distribution of Recall Probability](charts/01_p_recall_distribution.png)

### 2. The Ebbinghaus Forgetting Curve (`delta` vs. `p_recall`)
Mean recall declines smoothly and monotonically as time since last practice grows — from **0.909** (`< 1 hr`) down to **0.854** (`6+ mos`).

![The Ebbinghaus Forgetting Curve](charts/02_forgetting_curve_delta.png)

### 3. Prior Practice History (`history_seen` vs. `p_recall`)
Overall recall dips at `100+` repetitions due to **Simpson's Paradox**: stratifying by prior accuracy shows mastered words (`>90%` accuracy) remain above **92%** recall, while stubbornly difficult words (`<=70%` accuracy) drag down the aggregate mean.

![Prior Practice History vs Recall](charts/03_practice_history_vs_recall.png)

### Phase 1 Model Benchmark (Strict Anti-Leakage Split by `user_id`)
Evaluated on **99,739 test traces across 15,086 unseen learners** (`GroupShuffleSplit`, 0 overlapping users):

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Binary ROC-AUC (`p==1`) ↑ | Binary Accuracy (`p==1`) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoostingRegressor** *(Saved)* | **0.17138** | **0.27034** | **0.02805** | **0.60722** | **83.84%** |
| Linear Regression (Baseline) | 0.17202 | 0.27094 | 0.02367 | 0.60121 | 83.80% |
| Half-Life Regression (HLR) | 0.17259 | 0.27148 | 0.01978 | 0.59441 | 83.78% |
| *Reference: Simple Mean Predictor* | *0.17614* | *0.27421* | *0.00000* | *0.50000* | *83.78%* |
| *Reference: Binary Logistic Regression* | *0.21027* | *0.27724* | *-0.02216* | *0.60156* | *83.83%* |

---

## Phase 2: Streamlit App Features (`app.py`)

1. **Tab 1 — Dashboard & Streaks:**
   - **Base Streak** (days with `>= 30 min` studied **AND** `>= 1` passed quiz) + **Full Target Progress** (`180 min` / 3-hour daily goal bar).
   - **Syllabus Countdown:** days left until earliest `exam_date` + daily pace to finish **30 days early**.
   - **At Risk of Forgetting Today:** live priority table scored by `models/forgetting_model.pkl` via `src/predict.py` with color-coded badges (`🔴 <60%`, `🟡 60–80%`, `🟢 >80%`).
2. **Tab 2 — Upload Notes & Study Session (Proof-of-Work):**
   - Upload lecture PDFs (`pypdf`) or paste raw notes for any topic.
   - Built-in Pomodoro study timer + manual study-minutes logger.
   - Lightweight **TF-IDF + cosine similarity** chunk retrieval (~500-char overlapping chunks) feeding **`gemini-2.5-flash`** to generate a grounded 5-question Duolingo-style micro-quiz (with offline chunk preview & graceful missing-key guidance).
   - Passing (`>= 60%`) locks in the study session, updates `history_seen`, `history_correct`, `last_practiced_at`, and advances your streak.
3. **Tab 3 — Analytics & SQL Insights:**
   - 14-day daily study minutes chart (with 30-min & 180-min targets), topic accuracy breakdown, interactive 60-day simulated forgetting curve per topic, and a live multi-table SQL summary.
4. **Tab 4 — RAG Quality Evaluation (DS Portfolio Feature):**
   - Side-by-side audit view pairing each generated question with its exact retrieved source chunk.
   - Saves **Grounded in Notes**, **Accurate**, and **Good Difficulty** ratings to SQLite (`rag_evaluations`) and reports live **Groundedness %** and **Hallucination Rate %**.

---

## Project Structure

```text
forgetting curve project/
├── app.py                             # Phase 2: 4-tab Streamlit Study-Streak & RAG App
├── phase1_forgetting_model.ipynb      # Phase 1: Executed Jupyter Notebook walkthrough
├── requirements.txt                   # Lightweight Python 3.14-compatible dependencies
├── .env.example                       # Template for GEMINI_API_KEY
├── .gitignore                         # Ignores 1.3 GB CSV, .env, .venv/, local DB
├── data/
│   ├── learning_traces.13m.csv        # Raw Duolingo dataset (git-ignored)
│   ├── sample_500k.parquet            # Cached 500k sample (git-ignored)
│   └── study_app.db                   # Phase 2 SQLite 4-table database (git-ignored)
├── charts/
│   ├── 01_p_recall_distribution.png
│   ├── 02_forgetting_curve_delta.png
│   └── 03_practice_history_vs_recall.png
├── models/
│   ├── forgetting_model.pkl           # Best Phase 1 model (HistGradientBoostingRegressor)
│   └── model_metrics.json             # Evaluation metrics across all models
└── src/
    ├── config.py                      # Paths, constants, and schema metadata
    ├── data_loader.py                 # Memory-safe streaming sampler + Parquet cache
    ├── features.py                    # Shared leak-free feature engineering
    ├── eda.py                         # EDA stats & chart generation
    ├── modeling.py                    # GroupShuffleSplit, 3 models, evaluation & saving
    ├── predict.py                     # Shared Phase 1 -> Phase 2 predict_recall() helper
    ├── run_phase1.py                  # Phase 1 end-to-end CLI entrypoint
    ├── db.py                          # Phase 2 SQLite 4-table layer + demo seeder
    ├── rag_quiz.py                    # Phase 2 pypdf + TF-IDF + Gemini 2.5 Flash RAG engine
    └── analytics.py                   # Forgetting-risk scoring, streaks & syllabus countdown
```

---

