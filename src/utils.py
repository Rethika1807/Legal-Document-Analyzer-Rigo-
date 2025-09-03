from __future__ import annotations

import re
import gc
from typing import Iterable, List


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text efficiently with proper boundary handling."""
    if len(text) <= max_chars:
        return text
    
    # Try to truncate at word boundary for better readability
    truncated = text[:max_chars - 3]
    last_space = truncated.rfind(' ')
    if last_space > max_chars * 0.8:  # Only use word boundary if it's not too far back
        truncated = truncated[:last_space]
    
    return truncated + "..."


def chunk_text(text: str, max_chars: int, overlap: int = 0) -> List[str]:
    """Efficiently chunk text with word boundary awareness."""
    if max_chars <= 0:
        return [text]
    
    chunks: List[str] = []
    start = 0
    n = len(text)
    
    while start < n:
        end = min(n, start + max_chars)
        
        # Try to break at word boundary for better chunk quality
        if end < n:
            # Look for the last space within a reasonable range
            search_start = max(start, end - 100)
            last_space = text.rfind(' ', search_start, end)
            if last_space > search_start:
                end = last_space
        
        chunk = text[start:end].strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
        
        if end == n:
            break
        
        start = end - overlap if overlap > 0 else end
        if start < 0:
            start = 0
    
    return chunks

def clean_text(text: str) -> str:
    """Clean and normalize text for better processing."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    return text.strip()

def optimize_memory():
    """Force garbage collection to free up memory."""
    gc.collect()


