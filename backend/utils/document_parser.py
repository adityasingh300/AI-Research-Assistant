"""Unified Document Parser supporting PDF, DOCX, HTML, Markdown, and TXT."""

from __future__ import annotations

import os
from html.parser import HTMLParser
from typing import Tuple

import pdfplumber
from docx import Document
from utils.logger import parser_logger


class _SimpleHTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML text extractor used when BeautifulSoup is unavailable."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "meta", "link"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "meta", "link"}:
            self._skip = False
        elif tag.lower() in {"p", "div", "li", "br", "h1", "h2", "h3", "h4"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return "\n".join(line for line in " ".join(self._parts).splitlines() if line.strip())


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file using pdfplumber with pypdf fallback."""
    parser_logger.info(f"Extracting text from PDF: {file_path}")
    text_parts: list[str] = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_parts.append(page_text)
    except Exception as exc:
        parser_logger.warning(f"pdfplumber extraction warning: {exc}")

    text = "\n\n".join(text_parts)
    if not text.strip():
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception as exc:
            raise ValueError(f"Error extracting PDF: {exc}") from exc

    return text.strip()


def extract_text_from_docx(file_path: str) -> str:
    """Extract paragraphs and tables from a DOCX file."""
    parser_logger.info(f"Extracting text from DOCX: {file_path}")
    try:
        doc = Document(file_path)
        parts: list[str] = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)
    except Exception as exc:
        raise ValueError(f"Error extracting DOCX: {exc}") from exc


def extract_text_from_html(file_path: str) -> str:
    """Extract visible text from an HTML file."""
    parser_logger.info(f"Extracting text from HTML: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html_content = f.read()

        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html_content, "html.parser")
            for tag in soup(["script", "style", "meta", "link"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            lines = (line.strip() for line in text.splitlines())
            return "\n".join(line for line in lines if line)
        except ImportError:
            extractor = _SimpleHTMLTextExtractor()
            extractor.feed(html_content)
            return extractor.get_text()
    except Exception as exc:
        raise ValueError(f"Error extracting HTML: {exc}") from exc


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from a TXT or Markdown file."""
    parser_logger.info(f"Extracting text from TXT/MD: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as exc:
        raise ValueError(f"Error extracting TXT: {exc}") from exc


def extract_text_from_file(file_path: str) -> Tuple[str, str]:
    """Extract text from any supported document format."""
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    parsers = {
        ".pdf": (extract_text_from_pdf, "PDF"),
        ".docx": (extract_text_from_docx, "DOCX"),
        ".html": (extract_text_from_html, "HTML"),
        ".htm": (extract_text_from_html, "HTML"),
        ".txt": (extract_text_from_txt, "TXT"),
        ".md": (extract_text_from_txt, "MD"),
    }

    if ext not in parsers:
        supported = ", ".join(parsers.keys())
        raise ValueError(f"Unsupported file format: {ext}. Supported formats: {supported}")

    parser_func, file_type = parsers[ext]
    text = parser_func(file_path)

    if not text or len(text.strip()) < 10:
        raise ValueError(f"No meaningful text extracted from {file_type} file")

    return text, file_type


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks with validation against degenerate bounds."""
    if not text or not text.strip():
        return []
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_length:
            break
        start += step

    return chunks


SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".html", ".htm", ".txt", ".md"]
SUPPORTED_MIME_TYPES = [
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/html",
    "text/markdown",
    "text/plain",
]
