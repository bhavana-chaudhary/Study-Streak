"""Lightweight TF-IDF + Gemini 3.5 Flash Lite RAG Quiz Engine (Python 3.14 friendly)."""

from __future__ import annotations

import io
import json
import os
import re
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


class MissingAPIKeyError(RuntimeError):
    """Raised when no GEMINI_API_KEY is available from sidebar or .env."""


class QuizGenerationError(RuntimeError):
    """Raised when Gemini fails to return a valid structured quiz."""


def get_gemini_api_key(sidebar_api_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from sidebar input first, then environment/.env."""
    if sidebar_api_key and sidebar_api_key.strip():
        return sidebar_api_key.strip()
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_gemini_api_key_here":
        return env_key
    return ""


def extract_text_from_pdf(pdf_file: bytes | BinaryIO) -> str:
    """Extract readable text from an uploaded PDF file via `pypdf`."""
    stream = io.BytesIO(pdf_file) if isinstance(pdf_file, (bytes, bytearray)) else pdf_file
    reader = PdfReader(stream)
    pages_text: List[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", extracted).strip()
        if cleaned:
            pages_text.append(cleaned)
    return "\n\n".join(pages_text).strip()


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[str]:
    """Split lecture notes into overlapping ~500-character chunks cleanly."""
    cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step_min = max(chunk_size - overlap, 100)
    n = len(cleaned)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer breaking on a sentence boundary or space near the end
            window = cleaned[start:end]
            break_pos = max(window.rfind("\n\n"), window.rfind(". "), window.rfind(" "))
            if break_pos >= int(chunk_size * 0.55):
                end = start + break_pos + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + step_min)

    return chunks


def retrieve_relevant_chunks(
    notes_text: str,
    query: str,
    top_k: int = 4,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Retrieve the top-k most relevant note chunks using TF-IDF + cosine similarity."""
    chunks = chunk_text(notes_text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []

    k = min(max(top_k, 1), len(chunks))
    query_clean = (query or "").strip()
    if len(chunks) <= k or not query_clean:
        return [
            {"chunk_index": i, "score": 1.0, "text": c}
            for i, c in enumerate(chunks[:k])
        ]

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(chunks + [query_clean])
        chunk_vecs = tfidf_matrix[:-1]
        query_vec = tfidf_matrix[-1]
        sims = cosine_similarity(query_vec, chunk_vecs).ravel()
    except ValueError:
        # Fallback if notes contain only stop words or symbols
        sims = np.ones(len(chunks), dtype=float)

    top_indices = np.argsort(sims)[::-1][:k]
    return [
        {
            "chunk_index": int(idx),
            "score": round(float(sims[idx]), 4),
            "text": chunks[int(idx)],
        }
        for idx in top_indices
    ]


def _extract_json_payload(raw_text: str) -> Any:
    """Parse JSON safely even if wrapped in markdown code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _validate_quiz_items(
    parsed: Any,
    retrieved_chunks: List[Dict[str, Any]],
    expected_count: int = 5,
) -> List[Dict[str, Any]]:
    """Validate and normalize Gemini's JSON quiz response."""
    items = parsed.get("questions", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list) or not items:
        raise QuizGenerationError("Model returned empty or malformed quiz JSON.")

    fallback_chunk = retrieved_chunks[0]["text"] if retrieved_chunks else ""
    validated: List[Dict[str, Any]] = []

    for item in items[:expected_count]:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        options = item.get("options", [])
        if not question or not isinstance(options, list) or len(options) != 4:
            continue
        options_clean = [str(opt).strip() for opt in options]
        try:
            correct_idx = int(item.get("correct_index", 0))
        except (TypeError, ValueError):
            correct_idx = 0
        correct_idx = min(max(correct_idx, 0), 3)

        explanation = str(item.get("explanation", "Grounded directly in your study notes.")).strip()
        source_chunk = str(item.get("source_chunk", "")).strip() or fallback_chunk

        validated.append(
            {
                "question": question,
                "options": options_clean,
                "correct_index": correct_idx,
                "explanation": explanation,
                "source_chunk": source_chunk,
            }
        )

    if not validated:
        raise QuizGenerationError("No valid 4-option multiple-choice questions were parsed from Gemini.")

    return validated


def generate_micro_quiz(
    topic_name: str,
    notes_text: str,
    focus_query: str = "",
    api_key: Optional[str] = None,
    num_questions: int = 5,
    top_k: int = 4,
    model_name: str = "gemini-3.5-flash-lite",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate a grounded 5-question Duolingo-style micro-quiz using TF-IDF RAG + Gemini.

    Returns:
        Tuple of `(quiz_questions, retrieved_chunks)`.
    """
    if not notes_text or len(notes_text.strip()) < 40:
        raise QuizGenerationError(
            "Please add at least a short paragraph of lecture notes (40+ characters) before generating a quiz."
        )

    query = f"{topic_name} {focus_query}".strip()
    retrieved_chunks = retrieve_relevant_chunks(notes_text, query=query, top_k=top_k)

    resolved_key = get_gemini_api_key(api_key)
    if not resolved_key:
        raise MissingAPIKeyError(
            "No Gemini API key found. Enter your `GEMINI_API_KEY` in the sidebar "
            "(or add it to a `.env` file) to generate AI quizzes."
        )

    context_blocks = "\n\n".join(
        f"[CHUNK {i + 1} | similarity={c['score']:.3f}]\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )

    prompt = f"""You are a university Data Science tutor creating a Duolingo-style active-recall micro-quiz.

Topic: {topic_name}
Optional Focus: {focus_query or 'Core exam concepts'}

STRICT GROUNDING RULES:
1. Generate EXACTLY {num_questions} multiple-choice questions grounded STRICTLY in the retrieved note chunks below.
2. Do NOT introduce facts, formulas, or trivia that are not supported by the chunks.
3. Each question must have exactly 4 plausible options, a 0-based `correct_index` (0, 1, 2, or 3), a crisp 1–2 sentence `explanation`, and the exact `source_chunk` text from the chunks below that supports the answer.
4. Vary difficulty across conceptual understanding, edge cases, and exam traps.

RETRIEVED NOTE CHUNKS:
{context_blocks}

Return ONLY valid JSON matching this exact schema:
{{
  "questions": [
    {{
      "question": "string",
      "options": ["option A", "option B", "option C", "option D"],
      "correct_index": 0,
      "explanation": "string",
      "source_chunk": "exact supporting excerpt from the chunks above"
    }}
  ]
}}
"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        raw_text = response.text or ""
        parsed = _extract_json_payload(raw_text)
        quiz = _validate_quiz_items(parsed, retrieved_chunks, expected_count=num_questions)
        return quiz, retrieved_chunks
    except MissingAPIKeyError:
        raise
    except QuizGenerationError:
        raise
    except Exception as exc:
        raise QuizGenerationError(f"Gemini quiz generation failed: {exc}") from exc
