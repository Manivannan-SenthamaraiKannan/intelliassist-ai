"""
rag.py
------
Step 3 of IntelliAssist AI: the RAG pipeline.

RAG = Retrieval-Augmented Generation. Three stages:
  1. RETRIEVE: find the chunks most relevant to the question (vector_store.py)
  2. AUGMENT:  put those chunks into a prompt together with the question
  3. GENERATE: send the prompt to Gemini, which writes an answer based only on them

Because the model is told to answer from the document, its answers are
grounded in your file instead of its general training data. That's what
makes the answers trustworthy, and it's the core idea of the project.

The API key is read from:
  - a .env file (when running on your Mac)
  - Streamlit secrets (when deployed on Streamlit Cloud)
"""

import os

import google.generativeai as genai
from dotenv import load_dotenv

from utils.vector_store import search

# Read values from the .env file when running locally
load_dotenv()

# You can change this in your .env file if Google retires a model name.
# Options change over time; check https://ai.google.dev for current names.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_api_key():
    """Read the key from .env (local) or Streamlit secrets (cloud)."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            key = None
    return key


def configure_gemini():
    """Give the Gemini library your API key."""
    api_key = get_api_key()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to .env (local) or Streamlit secrets (cloud)."
        )
    genai.configure(api_key=api_key)


def build_prompt(question: str, retrieved: list, history: list) -> str:
    """
    Assemble the text we send to Gemini.

    retrieved: list of (chunk_text, score) from the search step
    history:   list of (role, message) pairs from the chat so far
    """
    # Number each excerpt so the model can cite "Source 1", "Source 2", etc.
    excerpts = "\n\n".join(
        f"[Source {i}]\n{chunk}" for i, (chunk, _score) in enumerate(retrieved, start=1)
    )

    # Only the last few messages, so the prompt doesn't grow forever
    recent = history[-6:]
    conversation = "\n".join(f"{role}: {message}" for role, message in recent)
    if not conversation:
        conversation = "(no earlier messages)"

    return f"""You are IntelliAssist, an assistant that answers questions about a document.

Rules:
- Answer using ONLY the document excerpts below.
- If the excerpts don't contain the answer, say: "I couldn't find that in the document."
- After each claim, cite the source it came from, like [Source 2].
- Keep answers clear and concise.

DOCUMENT EXCERPTS:
{excerpts}

CONVERSATION SO FAR:
{conversation}

QUESTION: {question}

ANSWER:"""


def answer_question(question: str, index, chunks: list, history: list, top_k: int = 4):
    """
    Run the full RAG pipeline for one question.

    Returns (answer_text, retrieved_chunks) so the UI can show the answer
    AND the sources it was based on.
    """
    configure_gemini()

    # Stage 1: retrieve
    retrieved = search(question, index, chunks, top_k=top_k)

    # Stage 2: augment
    prompt = build_prompt(question, retrieved, history)

    # Stage 3: generate
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)

    return response.text, retrieved
