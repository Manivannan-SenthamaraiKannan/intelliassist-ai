"""
document_loader.py
-------------------
Handles reading different file types (PDF, DOCX, TXT) and turning them
into plain text that the rest of the app can work with.

Why this file exists:
Each file type stores text differently under the hood, so each one
needs its own extraction logic. We keep that logic here, separate
from the main app, so app.py stays clean and readable.
"""

from pypdf import PdfReader
import docx


def extract_text_from_pdf(file) -> str:
    """Read a PDF file object and return all its text as one string."""
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:  # some pages (e.g. scanned images) may return None
            text += page_text + "\n"
    return text


def extract_text_from_docx(file) -> str:
    """Read a .docx file object and return all its text as one string."""
    document = docx.Document(file)
    paragraphs = [para.text for para in document.paragraphs]
    return "\n".join(paragraphs)


def extract_text_from_txt(file) -> str:
    """Read a plain .txt file object and return its text as a string."""
    return file.read().decode("utf-8")


def load_document(uploaded_file) -> str:
    """
    Main entry point: figures out the file type from its name
    and calls the right extraction function.

    uploaded_file: a Streamlit UploadedFile object (has .name and is file-like)
    Returns: the extracted text as a single string.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    elif filename.endswith(".txt"):
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")
