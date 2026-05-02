"""Hybrid RAG 搜索引擎的常量定义."""

import os

# ==================== RRF 融合参数 ====================
RRF_K: int = 60  # 倒数排序融合常数，默认为 60

# ==================== 切块参数 ====================
OVERLAP_CHARS: int = 50       # 块之间的字符重叠数
DEFAULT_CHUNK_SIZE: int = 500  # 默认最大块大小（字符数）

# ==================== 文件大小限制 ====================
MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB（字节）
MAX_FILE_SIZE_MB: int = 10              # 10MB

# ==================== 搜索参数 ====================
DEFAULT_TOP_K: int = 10   # 默认返回结果数量
VECTOR_TOP_K: int = 5    # 向量搜索候选数量
BM25_TOP_K: int = 10      # BM25 搜索候选数量
MIN_SCORE: float = 0.3    # 最低分数阈值

# ==================== 嵌入参数 ====================
DEFAULT_EMBEDDING_MODEL: str = "qwen3-embedding:0.6b"  # 默认嵌入模型
EMBEDDING_DIMENSION: int = 1024  # 嵌入向量维度

# ==================== BM25 参数 ====================
BM25_K1: float = 1.5  # BM25 k1 参数
BM25_B: float = 0.75   # BM25 b 参数

# ==================== Qdrant 参数 ====================
QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")        # Qdrant 服务地址
QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))        # Qdrant 服务端口
QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "hybrid_rag_chunks")  # 集合名称
QDRANT_VECTOR_SIZE: int = EMBEDDING_DIMENSION  # 向量维度

# ==================== BM25 索引文件 ====================
BM25_INDEX_DIR: str = os.getenv("BM25_INDEX_DIR", "./bm25_index")  # BM25 索引目录
BM25_INDEX_FILE: str = os.path.join(BM25_INDEX_DIR, "bm25_index.json")

# ==================== 支持的文件格式 ====================
SUPPORTED_FORMATS: list[str] = [".md"]  # 仅支持 Markdown

# ==================== 查询改写参数 ====================
DEFAULT_NUM_VARIANTS: int = 3  # 默认生成的查询变体数量

# ==================== 日志配置 ====================
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")  # 日志级别
