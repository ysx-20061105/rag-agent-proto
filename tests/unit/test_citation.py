"""Unit tests for citation tracking."""

import pytest
from rag.citation import CitationTracker
from rag.models import FusedResult, Citation, SourceInfo, Answer


class TestCitationTracker:
    """Test cases for CitationTracker."""

    def test_add_citations_empty_context(self):
        """Test with empty context."""
        tracker = CitationTracker()
        text, citations, sources = tracker.add_citations_to_answer(
            "Some answer",
            [],
        )

        assert text == "Some answer"
        assert citations == []
        assert sources == []

    def test_add_citations_basic(self):
        """Test basic citation addition."""
        tracker = CitationTracker()

        results = [
            FusedResult(
                chunk_id="c1",
                doc_id="d1",
                h1_title="Doc 1",
                h2_title="Section 1",
                content="This is important information about the topic.",
                fused_score=0.9,
            ),
            FusedResult(
                chunk_id="c2",
                doc_id="d1",
                h1_title="Doc 1",
                h2_title="Section 2",
                content="Additional details are provided here.",
                fused_score=0.8,
            ),
        ]

        answer_text = "The topic is covered in multiple sections."
        text, citations, sources = tracker.add_citations_to_answer(
            answer_text,
            results,
        )

        assert text == answer_text
        assert len(sources) == 2
        assert sources[0].h1_title == "Doc 1"
        assert sources[0].h2_title == "Section 1"

    def test_extract_excerpt_short(self):
        """Test excerpt extraction for short content."""
        tracker = CitationTracker()
        content = "Short content."

        excerpt = tracker._extract_excerpt(content)

        assert excerpt == "Short content."

    def test_extract_excerpt_long(self):
        """Test excerpt extraction with truncation."""
        tracker = CitationTracker()
        content = "This is a very long piece of content that exceeds the maximum length and should be truncated properly."

        excerpt = tracker._extract_excerpt(content, max_length=50)

        assert len(excerpt) <= 53  # 50 + "..."
        assert excerpt.endswith("...")

    def test_excerpt_markdown_cleanup(self):
        """Test that markdown is cleaned from excerpts."""
        tracker = CitationTracker()
        content = "# Heading\n\nThis is **bold** and [link](http://example.com)."

        excerpt = tracker._extract_excerpt(content, max_length=100)

        assert "#" not in excerpt
        assert "**" not in excerpt
        assert "[" not in excerpt

    def test_max_citations_limit(self):
        """Test that max_citations is respected."""
        tracker = CitationTracker()

        results = [
            FusedResult(
                chunk_id=f"c{i}",
                doc_id="d1",
                h1_title=f"Doc {i}",
                h2_title=f"Section {i}",
                content=f"Content {i}",
                fused_score=1.0 - i * 0.01,
            )
            for i in range(1, 21)
        ]

        text, citations, sources = tracker.add_citations_to_answer(
            "Answer text",
            results,
            max_citations=5,
        )

        assert len(sources) == 5

    def test_format_answer_with_citations(self):
        """Test answer formatting with sources."""
        tracker = CitationTracker()

        sources = [
            SourceInfo(
                index=1,
                h1_title="Main Title",
                h2_title="Section 1",
                excerpt="Important excerpt here.",
            ),
        ]

        answer = Answer(
            text="The answer is here.",
            citations=[],
            sources=sources,
        )

        formatted = tracker.format_answer_with_citations(answer)

        assert "Main Title" in formatted
        assert "Section 1" in formatted
        assert "Important excerpt" in formatted

    def test_format_answer_without_sources(self):
        """Test formatting without sources."""
        tracker = CitationTracker()

        answer = Answer(
            text="Just the text.",
            citations=[],
            sources=[],
        )

        formatted = tracker.format_answer_with_citations(answer, include_sources=False)

        assert formatted == "Just the text."
        assert "Sources" not in formatted

    def test_find_matching_segment(self):
        """Test finding matching segments."""
        tracker = CitationTracker()

        source = "The system uses machine learning algorithms."
        answer = "The system uses machine learning for processing."

        segment = tracker._find_matching_segment(answer, source)

        assert segment is not None
        assert "machine learning" in segment.lower()

    def test_find_matching_segment_no_match(self):
        """Test when no match is found."""
        tracker = CitationTracker()

        source = "Completely unrelated content."
        answer = "Something else entirely."

        segment = tracker._find_matching_segment(answer, source)

        assert segment is None

    def test_create_answer(self):
        """Test creating an Answer object."""
        tracker = CitationTracker()

        citations = [
            Citation(
                citation_id="cit-1",
                answer_segment="The answer",
                chunk_id="c1",
                doc_id="d1",
                h1_title="Doc",
                h2_title="Section",
                excerpt="Excerpt",
                source_index=1,
            ),
        ]

        sources = [
            SourceInfo(
                index=1,
                h1_title="Doc",
                h2_title="Section",
                excerpt="Excerpt",
            ),
        ]

        answer = tracker.create_answer("Generated answer", citations, sources)

        assert answer.text == "Generated answer"
        assert len(answer.citations) == 1
        assert len(answer.sources) == 1
