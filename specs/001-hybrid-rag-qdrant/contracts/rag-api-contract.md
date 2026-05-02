# RAG Pipeline API Contract

**Feature**: 001-hybrid-rag-qdrant
**Date**: 2026-04-30

## Core Functions

### 1. upload_document(file_path: str) -> UploadResult

**输入**:
- `file_path`: Markdown 文件路径

**输出**:
```python
class UploadResult:
    doc_id: str
    h1_title: str
    chunk_count: int
    status: str  # "indexed" | "failed"
    error: Optional[str]
```

**错误**:
- `FileFormatError`: 非 Markdown 文件
- `FileSizeError`: 超过 10MB
- `ParseError`: Markdown 解析失败

### 2. hybrid_search(query: str, top_k: int = 10) -> list[FusedResult]

**输入**:
- `query`: 用户查询文本
- `top_k`: 返回结果数量，默认 10

**输出**:
```python
class FusedResult:
    chunk_id: str
    doc_id: str
    h1_title: str        # 文档主标题
    h2_title: str        # Chunk 副标题
    content: str          # 块内容
    fused_score: float   # RRF 融合分数
    vector_score: float  # 向量相似度
    bm25_score: float    # BM25 分数
    vector_rank: int      # 向量检索排名
    bm25_rank: int       # BM25 检索排名
```

**处理流程**:
1. Query Rewrite: 生成 3 个扩展查询
2. 并行执行向量搜索和 BM25 搜索
3. RRF 融合 (k=60)
4. 去重
5. 返回 top_k 结果

### 3. rewrite_query(query: str) -> list[str]

**输入**:
- `query`: 原始查询

**输出**:
- 改写后的查询列表（默认 3 个）

### 4. generate_answer(query: str, context: list[FusedResult]) -> Answer

**输入**:
- `query`: 用户查询
- `context`: 检索结果

**输出**:
```python
class Answer:
    text: str
    citations: list[Citation]
    sources: list[SourceInfo]

class Citation:
    segment: str           # 被引用的答案片段
    source_index: int      # 引用编号 [1], [2], ...

class SourceInfo:
    index: int             # 引用编号
    h1_title: str          # 文档主标题
    h2_title: str          # Chunk 副标题
    excerpt: str           # 原文摘录
```

## Retrieval Parameters

| 参数 | 默认值 | 说明 |
|------|--------|------|
| top_k | 10 | 返回结果数量 |
| vector_top_k | 20 | 向量搜索候选数 |
| bm25_top_k | 20 | BM25 搜索候选数 |
| rrf_k | 60 | RRF 融合参数 |
| min_score | 0.0 | 最低分数阈值 |

## Similarity Metrics

### Vector Search
- **Cosine Similarity**: 默认，用于归一化向量
- **Dot Product**: 可选，用于非归一化向量

### BM25
- **k1**: 1.5
- **b**: 0.75

## Chunk Schema

```python
class Chunk:
    chunk_id: str
    doc_id: str
    h2_title: str        # 当前 H2 标题
    content: str          # 块内容（含重叠）
    start_char: int       # 在文档中的起始位置
    end_char: int         # 在文档中的结束位置
    overlap_chars: int    # 重叠字符数 (50)
```

## Error Handling

| 错误 | 错误码 | 处理 |
|------|--------|------|
| QdrantConnectionError | RAG-001 | 回退到 BM25-only |
| BM25IndexError | RAG-002 | 回退到向量搜索 |
| EmptyIndexError | RAG-003 | 返回空结果 + 提示 |
| EmbeddingError | RAG-004 | 返回错误，不生成答案 |
