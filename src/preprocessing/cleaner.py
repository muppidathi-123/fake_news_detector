"""Leakage-aware text cleaning for classical models."""

import re

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML = re.compile(r"<[^>]+>")
_REUTERS = re.compile(r"^\s*[A-Z][A-Z .'-]{1,40}\s*\(Reuters\)\s*-\s*", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalize text and remove common publisher-format leakage markers."""
    if not isinstance(text, str):
        return ""
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _REUTERS.sub(" ", text)
    text = text.lower()
    text = re.sub(r"[^\w\s'’-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

