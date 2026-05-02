"""Unit tests for RRF fusion algorithm."""

import pytest
from rag.fusion import RRFFusion
from rag.models import FusedResult


class TestRRFFusion:
    """Test cases for RRFFusion."""

    def test_fuse_empty_results(self):
        """Test fusion with empty results."""
        fusion = RRFFusion(k=60)
        result = fusion.fuse([], [], top_k=10)

        assert result == []

    def test_fuse_vector_only(self):
        """Test fusion with only vector results."""
        fusion = RRFFusion(k=60)

        vector_results = [
            {
                "chunk_id": "c1",
                "score": 0.9,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
            {
                "chunk_id": "c2",
                "score": 0.8,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 2",
                    "content": "Content 2",
                },
            },
        ]

        result = fusion.fuse(vector_results, [], top_k=10)

        assert len(result) == 2
        assert result[0].chunk_id == "c1"
        assert result[1].chunk_id == "c2"

    def test_fuse_bm25_only(self):
        """Test fusion with only BM25 results."""
        fusion = RRFFusion(k=60)

        bm25_results = [
            {
                "chunk_id": "c1",
                "score": 0.7,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
        ]

        result = fusion.fuse([], bm25_results, top_k=10)

        assert len(result) == 1
        assert result[0].chunk_id == "c1"

    def test_fuse_both_sources(self):
        """Test fusion with both vector and BM25 results."""
        fusion = RRFFusion(k=60)

        vector_results = [
            {
                "chunk_id": "c1",
                "score": 0.9,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
            {
                "chunk_id": "c2",
                "score": 0.8,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 2",
                    "content": "Content 2",
                },
            },
        ]

        bm25_results = [
            {
                "chunk_id": "c1",
                "score": 0.7,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
            {
                "chunk_id": "c3",
                "score": 0.6,
                "payload": {
                    "doc_id": "d2",
                    "h1_title": "Doc 2",
                    "h2_title": "Section 3",
                    "content": "Content 3",
                },
            },
        ]

        result = fusion.fuse(vector_results, bm25_results, top_k=10)

        assert len(result) == 3
        # c1 appears in both, should rank higher
        assert result[0].chunk_id == "c1"
        assert result[0].vector_rank == 1
        assert result[0].bm25_rank == 1

    def test_deduplication(self):
        """Test that duplicate chunks are handled."""
        fusion = RRFFusion(k=60)

        vector_results = [
            {
                "chunk_id": "c1",
                "score": 0.9,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
        ]

        bm25_results = [
            {
                "chunk_id": "c1",  # Same chunk
                "score": 0.7,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "Section 1",
                    "content": "Content 1",
                },
            },
        ]

        result = fusion.fuse(vector_results, bm25_results, top_k=10)

        # Should only have one result
        assert len(result) == 1
        assert result[0].chunk_id == "c1"
        # Should have scores from both
        assert result[0].vector_score is not None
        assert result[0].bm25_score is not None

    def test_top_k_limit(self):
        """Test top_k limiting."""
        fusion = RRFFusion(k=60)

        vector_results = [
            {
                "chunk_id": f"c{i}",
                "score": 1.0 - i * 0.1,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": f"Section {i}",
                    "content": f"Content {i}",
                },
            }
            for i in range(1, 11)
        ]

        result = fusion.fuse(vector_results, [], top_k=5)

        assert len(result) == 5

    def test_rrf_score_calculation(self):
        """Test RRF score calculation."""
        fusion = RRFFusion(k=60)

        # With k=60, first rank gives 1/(60+1) ≈ 0.0164
        vector_results = [
            {
                "chunk_id": "c1",
                "score": 0.9,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "S1",
                    "content": "C1",
                },
            },
            {
                "chunk_id": "c2",
                "score": 0.8,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "S2",
                    "content": "C2",
                },
            },
        ]

        bm25_results = [
            {
                "chunk_id": "c2",
                "score": 0.7,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": "S2",
                    "content": "C2",
                },
            },
        ]

        result = fusion.fuse(vector_results, bm25_results, top_k=10)

        # c1: only in vector at rank 1 → 1/(60+1) ≈ 0.0164
        # c2: vector rank 2 + bm25 rank 1 → 1/(60+2) + 1/(60+1) ≈ 0.0328
        c1_result = next(r for r in result if r.chunk_id == "c1")
        c2_result = next(r for r in result if r.chunk_id == "c2")

        assert abs(c1_result.fused_score - 1 / (60 + 1)) < 0.0001
        assert abs(c2_result.fused_score - (1 / (60 + 2) + 1 / (60 + 1))) < 0.0001

    def test_rank_assignment(self):
        """Test that ranks are assigned correctly."""
        fusion = RRFFusion(k=60)

        vector_results = [
            {
                "chunk_id": f"c{i}",
                "score": 1.0 - i * 0.1,
                "payload": {
                    "doc_id": "d1",
                    "h1_title": "Doc 1",
                    "h2_title": f"S{i}",
                    "content": f"C{i}",
                },
            }
            for i in range(1, 4)
        ]

        result = fusion.fuse(vector_results, [], top_k=10)

        assert result[0].rank == 1
        assert result[1].rank == 2
        assert result[2].rank == 3
