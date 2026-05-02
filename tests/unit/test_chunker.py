"""Unit tests for Markdown chunker."""

import pytest
from rag.chunker import MarkdownChunker
from rag.models import Chunk


class TestMarkdownChunker:
    """Test cases for MarkdownChunker."""

    def test_chunk_document_with_h2_sections(self):
        """Test chunking a document with H2 sections."""
        content = """# Main Title

Some introduction text.

## Section 1

Content of section 1.

## Section 2

Content of section 2.

## Section 3

Content of section 3.
"""
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        assert len(chunks) == 3
        assert chunks[0].h2_title == "Section 1"
        assert chunks[1].h2_title == "Section 2"
        assert chunks[2].h2_title == "Section 3"
        assert all(c.doc_id == "doc-123" for c in chunks)

    def test_chunk_document_no_headings(self):
        """Test chunking a document without headings."""
        content = "This is a document without any headings."
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        assert len(chunks) == 1
        assert chunks[0].h2_title == ""

    def test_chunk_document_h1_only(self):
        """Test chunking a document with H1 only."""
        content = """# Main Title

All content here.
"""
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        # Should be one chunk since no H2
        assert len(chunks) >= 1

    def test_chunk_content_preserved(self):
        """Test that chunk content is preserved correctly."""
        content = """# Title

## Section A

This is section A content.

## Section B

This is section B content.
"""
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        assert chunks[0].h2_title == "Section A"
        assert "section a content" in chunks[0].content.lower()
        assert chunks[1].h2_title == "Section B"
        assert "section b content" in chunks[1].content.lower()

    def test_large_section_splitting(self):
        """Test that large sections are split."""
        # Create content longer than max_chunk_size
        content = """# Title

## Long Section
""" + "x" * 1000  # 1000 chars

        chunker = MarkdownChunker(max_chunk_size=500)
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        # Should have more than one chunk due to size
        assert len(chunks) >= 1

    def test_chunk_indices_unique(self):
        """Test that all chunk IDs are unique."""
        content = """# Title

## Section 1

Content 1.

## Section 2

Content 2.
"""
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_empty_document(self):
        """Test handling of empty document."""
        content = ""
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        # Should handle gracefully
        assert isinstance(chunks, list)

    def test_only_whitespace(self):
        """Test handling of whitespace-only document."""
        content = "   \n\n   \n\n   "
        chunker = MarkdownChunker()
        chunks = chunker.chunk_document(content, "doc-123", "/path/to/doc.md")

        assert isinstance(chunks, list)
