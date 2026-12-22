"""Extract readable text from uploaded documents."""

from __future__ import annotations

import io
import logging

log = logging.getLogger(__name__)

DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
ODT = "application/vnd.oasis.opendocument.text"
PDF = "application/pdf"
TEXT_MIMES = ("text/", "application/json", "application/xml", "application/javascript", "application/x-yaml",
              "application/toml", "application/x-sh")  # fmt: skip
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".json", ".xml", ".csv", ".tsv", ".py", ".js", ".ts", ".html", ".css", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".log", ".sh", ".sql", ".java", ".c", ".cpp", ".h", ".rs", ".go", ".srt",
}  # fmt: skip
MAX_PDF_PAGES = 30


def is_document_readable(mime: str | None, file_name: str | None) -> bool:
    mime = mime or ""
    name = (file_name or "").lower()
    if mime in (DOCX, ODT, PDF) or name.endswith((".docx", ".odt", ".pdf")):
        return True
    return mime.startswith(TEXT_MIMES) or any(name.endswith(ext) for ext in TEXT_EXTENSIONS)


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def extract_text(data: bytes, mime: str | None, file_name: str | None) -> str:
    name = (file_name or "").lower()
    if mime == DOCX or name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs if p.text.strip())
    if mime == ODT or name.endswith(".odt"):
        from odf import teletype
        from odf import text as odf_text
        from odf.opendocument import load as odf_load

        document = odf_load(io.BytesIO(data))
        paragraphs = (teletype.extractText(p) for p in document.getElementsByType(odf_text.P))
        return "\n".join(p for p in paragraphs if p.strip())
    if mime == PDF or name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages[:MAX_PDF_PAGES]]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        if len(reader.pages) > MAX_PDF_PAGES:
            text += f"\n\n[only the first {MAX_PDF_PAGES} of {len(reader.pages)} pages were read]"
        return text
    return _decode(data)
