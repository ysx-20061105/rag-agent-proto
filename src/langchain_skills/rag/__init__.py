"""Hybrid RAG Search Engine Module.

A hybrid search engine combining Qdrant vector storage (HNSW) and BM25 full-text search,
with RRF (Reciprocal Rank Fusion) for result fusion.
"""

from .models import (
    Document,
    Chunk,
    Query,
    RetrievalResult,
    FusedResult,
    Citation,
    SourceInfo,
    UploadResult,
    Answer,
    DocumentStatus,
    RetrievalMethod,
)

# Import core modules
from .config import RAGConfig, QdrantConfig, EmbeddingConfig, BM25Config, SearchConfig, get_config, set_config
from .vector_store import QdrantHNSWStore
from .bm25_search import BM25Search
from .fusion import RRFFusion
from .exceptions import (
    RAGError,
    FileFormatError,
    FileSizeError,
    ParseError,
    IndexError,
    QdrantConnectionError,
    BM25IndexError,
    EmptyIndexError,
    EmbeddingError,
)
from .pipeline import HybridRAGPipeline

__all__ = [
    # Models
    "Document",
    "Chunk",
    "Query",
    "RetrievalResult",
    "FusedResult",
    "Citation",
    "SourceInfo",
    "UploadResult",
    "Answer",
    "DocumentStatus",
    "RetrievalMethod",
    # Exceptions
    "RAGError",
    "FileFormatError",
    "FileSizeError",
    "ParseError",
    "IndexError",
    "QdrantConnectionError",
    "BM25IndexError",
    "EmptyIndexError",
    "EmbeddingError",
    # Constants
    "RRF_K",
    "OVERLAP_CHARS",
    "MAX_FILE_SIZE",
    "DEFAULT_TOP_K",
    "VECTOR_TOP_K",
    "BM25_TOP_K",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_EMBEDDING_MODEL",
    "EMBEDDING_DIMENSION",
    "BM25_K1",
    "BM25_B",
    "QDRANT_HOST",
    "QDRANT_PORT",
    "QDRANT_COLLECTION",
    "QDRANT_VECTOR_SIZE",
    "BM25_INDEX_DIR",
    "BM25_INDEX_FILE",
    "SUPPORTED_FORMATS",
    "DEFAULT_NUM_VARIANTS",
    "LOG_LEVEL",
    # Config
    "RAGConfig",
    "QdrantConfig",
    "EmbeddingConfig",
    "BM25Config",
    "SearchConfig",
    "get_config",
    "set_config",
    # Core modules
    "QdrantHNSWStore",
    "BM25Search",
    "RRFFusion",
]
