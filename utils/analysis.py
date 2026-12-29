"""
analysis.py
-----------
Step 4 of IntelliAssist AI: extra NLP features.

  1. summarize_document()  -> Gemini writes a summary of the whole document
  2. analyze_message()     -> Gemini labels a user's message with its intent
                              (what they want) and sentiment (how they feel)
  3. key_terms()           -> TF-IDF finds the most important words in the
                              document. No AI API needed; it's pure statistics.

What is TF-IDF? It scores each word by how often it appears in the document
(TF) and how rare it is across all chunks (IDF). Words like "the" score low
because they're everywhere. Words like "depreciation" score high because they
appear often in this document but rarely elsewhere.
"""

import json

import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.rag import configure_gemini, MODEL_NAME

# Gemini can read a lot, but we cap the input so very long files stay fast and cheap.
MAX_CHARS = 60000


def _ask_gemini(prompt: str) -> str:
    """Send one prompt to Gemini and return the text reply."""
    configure_gemini()
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text


def summarize_document(text: str, style: str = "paragraph") -> str:
    """
    Summarize the document.

    style: "paragraph" for a short prose summary, or "bullets" for key points.
    The final line of the reply gives the document's overall tone.
    """
    body = text[:MAX_CHARS]

    if style == "bullets":
        length_instruction = "5 to 7 bullet points"
    else:
        length_instruction = "one paragraph of about 150 words"

    prompt = f"""Summarize the document below in {length_instruction}.
Then, on a new final line starting with "Tone:", state the document's overall tone
as one word: positive, neutral, or negative.

DOCUMENT:
{body}
"""
    return _ask_gemini(prompt)


def analyze_message(message: str) -> dict:
    """
    Label a user message with its intent and sentiment.

    Returns a dictionary like:
      {"intent": "question", "sentiment": "neutral", "sentiment_reason": "..."}
    """
    prompt = f"""Analyze the user message below.
Respond ONLY with a JSON object, no markdown and no extra text, with these keys:
- "intent": one of "question", "summarize", "explain", "compare", "other"
- "sentiment": one of "positive", "neutral", "negative"
- "sentiment_reason": a short phrase explaining the sentiment

MESSAGE: {message}
"""
    raw = _ask_gemini(prompt).strip()

    # Models sometimes wrap JSON in ```json ... ``` fences. Remove them if present.
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # If the model didn't return clean JSON, don't crash the app.
        return {"intent": "unknown", "sentiment": "unknown", "sentiment_reason": raw}


def key_terms(chunks: list[str], top_n: int = 10) -> list[str]:
    """
    Return the top_n most important words in the document using TF-IDF.

    Each chunk is treated as a "document". Words that appear often across
    chunks get higher scores, after rare filler words are removed.
    """
    vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
    matrix = vectorizer.fit_transform(chunks)

    # Add up each word's TF-IDF score across all chunks
    scores = matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()

    best = scores.argsort()[::-1][:top_n]
    return [words[i] for i in best]
