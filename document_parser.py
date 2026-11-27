"""
Document Parser & Text Extractor.
Extracts clean plain text from .txt, .md, .docx, and .pdf documents.
Uses standard library where possible and pypdf when available.
"""

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Tuple, Dict, Any


def extract_text_from_file(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """
    Extracts text from a given document path.
    Supports .txt, .md, .docx, .pdf, .rtf, .csv, .json.
    Returns:
        tuple: (extracted_text, metadata_dict)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    _, ext = os.path.splitext(file_path.lower())
    filename = os.path.basename(file_path)

    raw_text = ""

    if ext in [".txt", ".md", ".markdown", ".csv", ".json", ".rst", ".log", ".py", ".html"]:
        raw_text = _extract_plain_text(file_path)
    elif ext == ".docx":
        raw_text = _extract_docx_text(file_path)
    elif ext == ".pdf":
        raw_text = _extract_pdf_text(file_path)
    else:
        # Fallback to plain text attempt
        try:
            raw_text = _extract_plain_text(file_path)
        except Exception:
            raise ValueError(f"Unsupported file format: '{ext}'. Supported formats: .txt, .docx, .pdf, .md")

    cleaned_text = _clean_text(raw_text)

    words = cleaned_text.split()
    sentences = [s.strip() for s in re.split(r'[.!?]+', cleaned_text) if s.strip()]

    meta = {
        "filename": filename,
        "file_path": file_path,
        "extension": ext,
        "char_count": len(cleaned_text),
        "word_count": len(words),
        "sentence_count": len(sentences),
    }

    return cleaned_text, meta


def _extract_plain_text(file_path: str) -> str:
    """Reads a text file with various encoding fallbacks."""
    for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(file_path, "rb") as f:
        return f.read().decode("utf-8", errors="ignore")


def _extract_docx_text(file_path: str) -> str:
    """Extracts text from a .docx file without requiring external docx libraries."""
    try:
        with zipfile.ZipFile(file_path) as docx_zip:
            xml_content = docx_zip.read("word/document.xml")
            tree = ET.fromstring(xml_content)
            # XML namespace for wordprocessingml
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = []
            for p in tree.iterfind(".//w:p", ns):
                texts = [node.text for node in p.iterfind(".//w:t", ns) if node.text]
                if texts:
                    paragraphs.append("".join(texts))
            return "\n\n".join(paragraphs)
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from Word document ({file_path}): {e}")


def _extract_pdf_text(file_path: str) -> str:
    """Extracts text from a PDF file using pypdf or a lightweight fallback parser."""
    try:
        import pypdf
        reader = pypdf.PdfReader(file_path)
        pages_text = []
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                pages_text.append(txt.strip())
        if pages_text:
            return "\n\n".join(pages_text)
    except ImportError:
        pass
    except Exception as e:
        # Fall through to basic stream extraction if pypdf fails
        pass

    # Lightweight regex stream extraction fallback
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        # Find text inside BT ... ET blocks
        text_chunks = []
        # Look for literal strings in parentheses (Text) Tj
        matches = re.findall(rb'\(([^\)\\]*(?:\\.[^\)\\]*)*)\)\s*Tj', data)
        for m in matches:
            decoded = m.decode("latin-1", errors="ignore")
            # Unescape basic PDF escape sequences
            decoded = decoded.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\(", "(").replace(r"\)", ")")
            if decoded.strip():
                text_chunks.append(decoded)
        if text_chunks:
            return " ".join(text_chunks)
    except Exception:
        pass

    raise RuntimeError("Could not extract text from PDF. Please ensure pypdf is installed or paste text directly.")


def _clean_text(text: str) -> str:
    """Normalizes whitespace and removes null characters."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    # Normalize CRLF / CR to LF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
