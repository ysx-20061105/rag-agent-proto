"""Hybrid RAG 搜索引擎的数据模型定义."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class DocumentStatus(Enum):
    """文档生命周期状态."""

    PENDING = "pending"      # 待处理
    INDEXING = "indexing"    # 索引中
    INDEXED = "indexed"      # 已索引
    FAILED = "failed"        # 失败


class RetrievalMethod(Enum):
    """检索方法枚举."""

    VECTOR = "vector"  # 向量检索
    BM25 = "bm25"      # BM25 检索


@dataclass
class Document:
    """RAG 系统中的文档实体."""

    doc_id: str                    # 文档唯一标识
    h1_title: str                  # Markdown H1 主标题
    file_path: str                 # 源文件路径
    file_size: int                 # 文件大小（字节）
    created_at: datetime = field(default_factory=datetime.now)  # 创建时间
    chunk_count: int = 0           # 生成的 chunk 数量
    status: DocumentStatus = DocumentStatus.PENDING  # 文档状态


@dataclass
class Chunk:
    """文档的文本块."""

    chunk_id: str              # Chunk 唯一标识
    doc_id: str                # 所属文档 ID
    h1_title: str              # 文档主标题（H1）
    h2_title: str              # 当前 H2 副标题
    chunk_index: int           # 在文档中的顺序
    content: str                # 块文本内容
    content_length: int         # 字符数
    overlap_content: Optional[str] = None  # 重叠部分文本（50 字符）
    vector_id: Optional[str] = None        # Qdrant 中对应的 vector ID
    bm25_doc_id: Optional[int] = None      # BM25 索引中的 doc ID
    start_char: int = 0                     # 在文档中的起始位置
    end_char: int = 0                       # 在文档中的结束位置


@dataclass
class Query:
    """用户查询."""

    query_id: str
    original_text: str                            # 原始查询文本
    rewritten_queries: list[str] = field(default_factory=list)  # 改写后的查询列表
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class RetrievalResult:
    """单条检索结果."""

    result_id: str
    chunk_id: str
    retrieval_method: RetrievalMethod  # 检索方法
    similarity_score: float             # 相似度分数
    rank: int                           # 在该方法中的排名


@dataclass
class FusedResult:
    """混合搜索的融合结果."""

    chunk_id: str
    doc_id: str
    h1_title: str           # 文档主标题
    h2_title: str           # Chunk 副标题
    content: str              # 块内容
    fused_score: float        # RRF 融合分数
    vector_score: Optional[float] = None   # 向量相似度
    bm25_score: Optional[float] = None    # BM25 分数
    vector_rank: Optional[int] = None     # 向量检索排名
    bm25_rank: Optional[int] = None       # BM25 排名
    rank: int = 0                         # 最终融合排名


@dataclass
class Citation:
    """答案中的引用."""

    citation_id: str
    answer_segment: str     # 被引用的答案片段
    chunk_id: str          # 源 Chunk ID
    doc_id: str            # 源文档 ID
    h1_title: str          # 源文档主标题
    h2_title: str          # 源 Chunk 副标题
    excerpt: str            # 原文摘录
    source_index: int = 0  # 引用编号


@dataclass
class SourceInfo:
    """引用的来源信息."""

    index: int       # 引用编号
    h1_title: str    # 文档主标题
    h2_title: str    # Chunk 副标题
    excerpt: str      # 原文摘录


@dataclass
class Answer:
    """带引用的生成答案."""

    text: str
    citations: list[Citation]
    sources: list[SourceInfo] = field(default_factory=list)


@dataclass
class UploadResult:
    """文档上传操作的结果."""

    doc_id: str
    h1_title: str
    chunk_count: int
    status: str              # "indexed" | "failed"
    error: Optional[str] = None
