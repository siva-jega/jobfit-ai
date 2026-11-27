"""Read resumes and job descriptions from PDF, DOCX, Markdown or plain text."""

from __future__ import annotations

from pathlib import Path


def read_document(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    if suffix in {".txt", ".md", ""}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"unsupported file type: {suffix} (use .pdf, .docx, .txt or .md)")
