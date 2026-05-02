"""Hybrid RAG 搜索引擎的配置管理."""

import os
from dataclasses import dataclass, field
from typing import Optional

from .constants import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, QDRANT_VECTOR_SIZE,
    BM25_INDEX_DIR, DEFAULT_EMBEDDING_MODEL, DEFAULT_TOP_K,
    VECTOR_TOP_K, BM25_TOP_K, RRF_K, DEFAULT_NUM_VARIANTS, LOG_LEVEL, MIN_SCORE,
)


@dataclass
class QdrantConfig:
    """Qdrant 向量存储配置."""

    host: str = QDRANT_HOST
    port: int = QDRANT_PORT
    collection: str = QDRANT_COLLECTION
    vector_size: int = QDRANT_VECTOR_SIZE
    distance: str = "Cosine"  # Cosine 或 Dot
    timeout: int = 30         # 超时时间（秒）

    @property
    def url(self) -> str:
        """获取 Qdrant 服务 URL."""
        return f"http://{self.host}:{self.port}"


@dataclass
class EmbeddingConfig:
    """嵌入模型配置."""

    model_name: str = DEFAULT_EMBEDDING_MODEL
    batch_size: int = 32
    device: str = "cpu"   # cpu 或 cuda
    normalize: bool = True
    # Ollama 配置
    provider: str = "ollama"  # ollama 或 sentence_transformers
    ollama_host: str = "http://localhost:11434"


@dataclass
class LLMConfig:
    """LLM 配置."""

    provider: str = "anthropic"  # anthropic, ollama, openai
    model_name: str = "claude-sonnet-4-5-20250514"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 1000
    temperature: float = 1.0


@dataclass
class BM25Config:
    """BM25 搜索配置."""

    index_dir: str = BM25_INDEX_DIR
    k1: float = 1.5
    b: float = 0.75


@dataclass
class SearchConfig:
    """搜索配置."""

    top_k: int = DEFAULT_TOP_K
    vector_top_k: int = VECTOR_TOP_K
    bm25_top_k: int = BM25_TOP_K
    rrf_k: int = RRF_K
    min_score: float = MIN_SCORE
    num_query_variants: int = DEFAULT_NUM_VARIANTS


@dataclass
class RAGConfig:
    """RAG 主配置."""

    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    search: SearchConfig = field(default_factory=SearchConfig)
    log_level: str = LOG_LEVEL

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """从环境变量创建配置."""
        return cls(
            qdrant=QdrantConfig(
                host=os.getenv("QDRANT_HOST", QDRANT_HOST),
                port=int(os.getenv("QDRANT_PORT", str(QDRANT_PORT))),
                collection=os.getenv("QDRANT_COLLECTION", QDRANT_COLLECTION),
                vector_size=int(os.getenv("QDRANT_VECTOR_SIZE", str(QDRANT_VECTOR_SIZE))),
            ),
            embedding=EmbeddingConfig(
                model_name=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
                batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
                device=os.getenv("EMBEDDING_DEVICE", "cpu"),
                provider=os.getenv("EMBEDDING_PROVIDER", "ollama"),
                ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            ),
            bm25=BM25Config(
                index_dir=os.getenv("BM25_INDEX_DIR", BM25_INDEX_DIR),
            ),
            search=SearchConfig(
                top_k=int(os.getenv("SEARCH_TOP_K", str(DEFAULT_TOP_K))),
                vector_top_k=int(os.getenv("VECTOR_TOP_K", str(VECTOR_TOP_K))),
                bm25_top_k=int(os.getenv("BM25_TOP_K", str(BM25_TOP_K))),
                rrf_k=int(os.getenv("RRF_K", str(RRF_K))),
                num_query_variants=int(os.getenv("NUM_QUERY_VARIANTS", str(DEFAULT_NUM_VARIANTS))),
            ),
            log_level=os.getenv("LOG_LEVEL", LOG_LEVEL),
        )


# 全局配置实例
_config: Optional[RAGConfig] = None


def get_config() -> RAGConfig:
    """获取或创建全局配置实例."""
    global _config
    if _config is None:
        _config = RAGConfig.from_env()
    return _config


def set_config(config: RAGConfig) -> None:
    """设置全局配置实例."""
    global _config
    _config = config


if __name__ == '__main__':
    print(RAGConfig().from_env().qdrant.host)