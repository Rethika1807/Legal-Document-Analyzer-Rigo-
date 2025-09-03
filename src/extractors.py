from __future__ import annotations

import io
import re
from typing import BinaryIO

import PyPDF2
import docx  # python-docx


def extract_text_from_pdf(file_obj: BinaryIO | io.BytesIO) -> str:
    """Extract text from a PDF file-like object with optimizations."""
    reader = PyPDF2.PdfReader(file_obj)
    pages_text: list[str] = []
    
    # Process pages in batches for better memory management
    batch_size = 10
    total_pages = len(reader.pages)
    
    for i in range(0, total_pages, batch_size):
        batch_end = min(i + batch_size, total_pages)
        batch_pages = reader.pages[i:batch_end]
        
        for page in batch_pages:
            try:
                page_text = page.extract_text() or ""
                # Clean up text for better processing
                page_text = re.sub(r'\s+', ' ', page_text)  # Normalize whitespace
                page_text = page_text.strip()
                if page_text:  # Only add non-empty pages
                    pages_text.append(page_text)
            except Exception:
                continue  # Skip problematic pages
    
    return "\n".join(pages_text).strip()


def extract_text_from_docx(file_obj: BinaryIO | io.BytesIO) -> str:
    """Extract text from a DOCX file-like object with optimizations."""
    document = docx.Document(file_obj)
    
    # Extract text more efficiently
    paragraphs = []
    for p in document.paragraphs:
        text = p.text.strip()
        if text:  # Only process non-empty paragraphs
            # Clean up text formatting
            text = re.sub(r'\s+', ' ', text)
            paragraphs.append(text)
    
    return "\n".join(paragraphs).strip()


def extract_text_from_txt(file_obj: BinaryIO | io.BytesIO, encoding: str = "utf-8") -> str:
    """Extract text from a TXT file-like object with optimizations."""
    if hasattr(file_obj, "read"):
        data = file_obj.read()
        if isinstance(data, bytes):
            text = data.decode(encoding, errors="ignore")
        else:
            text = str(data)
        
        # Clean up text formatting
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    raise TypeError("file_obj must be a file-like object with .read()")


def extract_text_by_extension(file_obj: BinaryIO | io.BytesIO, filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf(file_obj)
    if lower.endswith(".docx"):
        return extract_text_from_docx(file_obj)
    if lower.endswith(".txt"):
        return extract_text_from_txt(file_obj)
    raise ValueError(f"Unsupported file type for: {filename}")


