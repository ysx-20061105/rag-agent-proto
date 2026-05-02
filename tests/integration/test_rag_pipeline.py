"""Integration tests for Hybrid RAG Pipeline."""

import pytest
from unittest.mock import MagicMock, patch

from langchain_skills.rag import HybridRAGPipeline, RAGConfig, FusedResult


class TestHybridRAGPipeline:
    """Integration tests for HybridRAGPipeline."""

    def test_pipeline_initialization(self):
        """Test pipeline can be initialized."""
        with patch("rag.pipeline.QdrantHNSWStore"), \
             patch("rag.pipeline.BM25Search"):
            pipeline = HybridRAGPipeline()

            assert pipeline.vector_store is not None
            assert pipeline.bm25_search is not None
            assert pipeline.fusion is not None
            assert pipeline.uploader is not None
            assert pipeline.query_rewrite is not None
            assert pipeline.citation_tracker is not None

    def test_pipeline_with_custom_config(self):
        """Test pipeline with custom configuration."""
        with patch("rag.pipeline.QdrantHNSWStore"), \
             patch("rag.pipeline.BM25Search"):

            config = RAGConfig()
            pipeline = HybridRAGPipeline(config=config)

            assert pipeline.config == config

    def test_search_returns_fused_results(self):
        """Test that search returns fused results."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            # Setup mocks
            mock_vs_instance = MagicMock()
            mock_vs_instance.search.return_value = [
                {
                    "chunk_id": "c1",
                    "score": 0.9,
                    "payload": {
                        "doc_id": "d1",
                        "h1_title": "Test Doc",
                        "h2_title": "Section 1",
                        "content": "Test content",
                    },
                },
            ]
            mock_vs.return_value = mock_vs_instance

            mock_bm25_instance = MagicMock()
            mock_bm25_instance.search.return_value = [
                {
                    "chunk_id": "c2",
                    "score": 0.7,
                    "payload": {
                        "doc_id": "d1",
                        "h1_title": "Test Doc",
                        "h2_title": "Section 2",
                        "content": "More content",
                    },
                },
            ]
            mock_bm25.return_value = mock_bm25_instance

            pipeline = HybridRAGPipeline()
            results = pipeline.search("test query", use_rewrite=False)

            assert isinstance(results, list)
            if results:
                assert isinstance(results[0], FusedResult)
                assert hasattr(results[0], "chunk_id")
                assert hasattr(results[0], "fused_score")

    def test_search_with_query_rewrite(self):
        """Test search with query rewrite enabled."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25, \
             patch("rag.pipeline.QueryRewrite") as mock_rewrite:
            mock_vs.return_value = MagicMock()
            mock_vs.return_value.search.return_value = []
            mock_bm25.return_value = MagicMock()
            mock_bm25.return_value.search.return_value = []

            mock_rewrite_instance = MagicMock()
            mock_rewrite_instance.rewrite.return_value = [
                "test query",
                "test query expanded",
            ]
            mock_rewrite.return_value = mock_rewrite_instance

            pipeline = HybridRAGPipeline()
            results = pipeline.search("test query", use_rewrite=True)

            # Query rewrite should have been called
            mock_rewrite_instance.rewrite.assert_called_once_with("test query")

    def test_deduplication(self):
        """Test result deduplication in search."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs_instance = MagicMock()
            mock_vs_instance.search.return_value = [
                {
                    "chunk_id": "c1",
                    "score": 0.9,
                    "payload": {
                        "doc_id": "d1",
                        "h1_title": "Doc",
                        "h2_title": "S1",
                        "content": "Content 1",
                    },
                },
                {
                    "chunk_id": "c1",  # Duplicate
                    "score": 0.8,
                    "payload": {
                        "doc_id": "d1",
                        "h1_title": "Doc",
                        "h2_title": "S1",
                        "content": "Content 1",
                    },
                },
            ]
            mock_vs.return_value = mock_vs_instance

            mock_bm25_instance = MagicMock()
            mock_bm25_instance.search.return_value = []
            mock_bm25.return_value = mock_bm25_instance

            pipeline = HybridRAGPipeline()
            results = pipeline.search("test", use_rewrite=False)

            # Should only have one result for c1
            chunk_ids = [r.chunk_id for r in results]
            assert len(set(chunk_ids)) == len(chunk_ids)

    def test_search_empty_results(self):
        """Test search with no results."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs.return_value = MagicMock()
            mock_vs.return_value.search.return_value = []
            mock_bm25.return_value = MagicMock()
            mock_bm25.return_value.search.return_value = []

            pipeline = HybridRAGPipeline()
            results = pipeline.search("nonexistent", use_rewrite=False)

            assert results == []

    def test_upload_document(self):
        """Test document upload."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs.return_value = MagicMock()
            mock_vs.return_value.embed_texts.return_value = [[0.1] * 384]
            mock_vs.return_value.add_chunks.return_value = ["v1"]

            mock_bm25.return_value = MagicMock()

            pipeline = HybridRAGPipeline()

            # Create a temp markdown file
            import tempfile
            import os

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".md",
                delete=False,
                encoding="utf-8",
            ) as f:
                f.write("# Test Document\n\nTest content.")
                temp_path = f.name

            try:
                result = pipeline.upload(temp_path)
                assert result.doc_id != ""
                assert result.status == "indexed"
                assert result.chunk_count >= 1
            finally:
                os.unlink(temp_path)

    def test_search_and_answer(self):
        """Test search and answer generation."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs_instance = MagicMock()
            mock_vs_instance.search.return_value = [
                {
                    "chunk_id": "c1",
                    "score": 0.9,
                    "payload": {
                        "doc_id": "d1",
                        "h1_title": "Test Doc",
                        "h2_title": "Section 1",
                        "content": "Important information about testing.",
                    },
                },
            ]
            mock_vs.return_value = mock_vs_instance

            mock_bm25_instance = MagicMock()
            mock_bm25_instance.search.return_value = []
            mock_bm25.return_value = mock_bm25_instance

            pipeline = HybridRAGPipeline()
            answer = pipeline.search_and_answer("test query")

            assert answer is not None
            assert hasattr(answer, "text")
            assert hasattr(answer, "sources")

    def test_get_stats(self):
        """Test pipeline stats."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs.return_value = MagicMock()
            mock_vs.return_value.count.return_value = 100
            mock_bm25.return_value = MagicMock()
            mock_bm25.return_value.count.return_value = 50

            pipeline = HybridRAGPipeline()
            stats = pipeline.get_stats()

            assert stats["vector_count"] == 100
            assert stats["bm25_count"] == 50

    def test_delete_document(self):
        """Test document deletion."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs.return_value = MagicMock()
            mock_vs.return_value.delete_by_doc_id.return_value = True
            mock_bm25.return_value = MagicMock()

            pipeline = HybridRAGPipeline()
            result = pipeline.delete_document("test-doc-id")

            assert result is True
            mock_vs.return_value.delete_by_doc_id.assert_called_once_with("test-doc-id")

    def test_close(self):
        """Test pipeline cleanup."""
        with patch("rag.pipeline.QdrantHNSWStore") as mock_vs, \
             patch("rag.pipeline.BM25Search") as mock_bm25:
            mock_vs.return_value = MagicMock()
            mock_bm25.return_value = MagicMock()

            pipeline = HybridRAGPipeline()
            pipeline.close()

            mock_vs.return_value.close.assert_called_once()
            mock_bm25.return_value.save.assert_called_once()

    def test_search(self):
        pipeline = HybridRAGPipeline()
        results = pipeline.search("什么是LangChain Skills Agent")
        print("\n")
        for result in results:
            print(result)
