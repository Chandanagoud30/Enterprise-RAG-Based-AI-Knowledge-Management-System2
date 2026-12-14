import pytest
from app.document_loader import chunk_text, extract_text

def test_chunk_text_returns_chunks():
    chunks = chunk_text("alpha beta gamma delta epsilon", chunk_size=12, overlap=3)
    assert len(chunks) > 1
    assert all(chunks)

def test_chunk_text_empty_input():
    assert chunk_text("   ") == []

def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)

def test_extract_text_rejects_unsupported_file():
    with pytest.raises(ValueError):
        extract_text("malware.exe", b"content")
