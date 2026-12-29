"""
app.py
------
IntelliAssist AI, complete feature set so far.
Step 1: upload and extract text (PDF, DOCX, TXT)
Step 2: chunk, embed, and search by meaning
Step 3: RAG chat with sources and conversation history
Step 4: summary, key terms, and intent/sentiment analysis

Run with:
    python -m streamlit run app.py
"""

import streamlit as st
from utils.document_loader import load_document
from utils.vector_store import chunk_text, build_index
from utils.rag import answer_question
from utils.analysis import summarize_document, analyze_message, key_terms

st.set_page_config(page_title="IntelliAssist AI", page_icon="📄")

st.title("📄 IntelliAssist AI")
st.caption("Upload a document, then ask questions about it.")

# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("1. Upload")
    uploaded_file = st.file_uploader(
        "PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
    )

    if st.session_state.get("document_name"):
        st.success(f"Loaded: {st.session_state['document_name']}")
        st.caption(f"{len(st.session_state['chunks'])} chunks indexed")

    if st.button("Clear chat"):
        st.session_state["history"] = []
        st.rerun()

# ---------- Process a new upload ----------
if uploaded_file is not None:
    # Only rebuild when a NEW file is uploaded, not on every interaction
    if st.session_state.get("document_name") != uploaded_file.name:
        with st.spinner("Reading and indexing document..."):
            try:
                text = load_document(uploaded_file)
                chunks = chunk_text(text)
                index = build_index(chunks)
            except Exception as e:
                st.error(f"Could not process this file: {e}")
                st.stop()

        st.session_state["document_name"] = uploaded_file.name
        st.session_state["document_text"] = text
        st.session_state["chunks"] = chunks
        st.session_state["index"] = index
        st.session_state["history"] = []   # new document, fresh conversation
        st.session_state["summary"] = None  # clear any old summary

# ---------- Require a document before going further ----------
if "document_name" not in st.session_state:
    st.info("👈 Upload a document in the sidebar to get started.")
    st.stop()

if "history" not in st.session_state:
    st.session_state["history"] = []

document_text = st.session_state["document_text"]
chunks = st.session_state["chunks"]
index = st.session_state["index"]

# ---------- Insights panels (Step 4) ----------
with st.expander("📝 Summary"):
    style = st.radio(
        "Summary style",
        ["Paragraph", "Bullet points"],
        horizontal=True,
        key="summary_style",
    )
    if st.button("Generate summary"):
        with st.spinner("Writing summary..."):
            try:
                st.session_state["summary"] = summarize_document(
                    document_text,
                    style="bullets" if style == "Bullet points" else "paragraph",
                )
            except Exception as e:
                st.error(f"Summary failed: {e}")

    if st.session_state.get("summary"):
        st.markdown(st.session_state["summary"])

with st.expander("🔑 Key terms"):
    try:
        terms = key_terms(chunks)
        st.write(", ".join(terms))
        st.caption("Most important words in the document, ranked by TF-IDF.")
    except Exception as e:
        st.caption(f"Could not extract key terms: {e}")

st.divider()

# ---------- Chat history ----------
for role, message in st.session_state["history"]:
    with st.chat_message(role):
        st.markdown(message)

# ---------- New question ----------
question = st.chat_input("Ask a question about your document...")

if question:
    # Show the user's message right away
    st.session_state["history"].append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

        # Intent and sentiment of the question (Step 4)
        try:
            analysis = analyze_message(question)
            st.caption(
                f"Intent: **{analysis.get('intent', 'unknown')}** · "
                f"Sentiment: **{analysis.get('sentiment', 'unknown')}**"
            )
        except Exception:
            pass  # analysis is a bonus; don't block the answer if it fails

    # Generate and show the answer
    with st.chat_message("assistant"):
        with st.spinner("Searching document and writing answer..."):
            try:
                answer, sources = answer_question(
                    question=question,
                    index=index,
                    chunks=chunks,
                    history=st.session_state["history"][:-1],
                )
            except Exception as e:
                answer = f"Something went wrong: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("View sources"):
                for i, (chunk, score) in enumerate(sources, start=1):
                    st.markdown(f"**Source {i}** (relevance: {score:.2f})")
                    st.info(chunk[:500] + ("..." if len(chunk) > 500 else ""))

    st.session_state["history"].append(("assistant", answer))
