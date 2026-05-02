# Data Model: Hybrid RAG Search Engine

**Feature**: 001-hybrid-rag-qdrant
**Date**: 2026-04-30

## Entity Definitions

### Document

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| doc_id | string (UUID) | 文档唯一标识 | 主键 |
| h1_title | string | Markdown H1 标题（主标题） | 非空 |
| file_path | string | 源文件路径 | 用于引用 |
| file_size | integer | 文件大小（字节） | <= 10MB |
| created_at | datetime | 上传时间 | 自动生成 |
| chunk_count | integer | 生成的 chunk 数量 | >= 0 |
| status | enum | 文档状态 | pending/indexing/indexed/failed |

### Chunk

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| chunk_id | string (UUID) | Chunk 唯一标识 | 主键 |
| doc_id | string (UUID) | 所属文档 ID | 外键 -> Document |
| h2_title | string | 当前 H2 标题（副标题） | 非空 |
| chunk_index | integer | 在文档中的顺序 | >= 0 |
| content | string | 块文本内容 | 非空 |
| content_length | integer | 字符数 | >= 0 |
| overlap_content | string | 重叠部分文本（50 字符） | 可选 |
| vector_id | string | Qdrant 中对应的 vector ID | 索引后填充 |
| bm25_doc_id | integer | BM25 索引中的 doc ID | 索引后填充 |

### Query

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| query_id | string (UUID) | 查询唯一标识 | 主键 |
| original_text | string | 原始查询文本 | 非空 |
| rewritten_queries | list[string] | 改写后的查询列表 | 默认 3 个 |
| created_at | datetime | 查询时间 | 自动生成 |

### RetrievalResult

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| result_id | string (UUID) | 结果唯一标识 | 主键 |
| chunk_id | string (UUID) | 引用的 Chunk ID | 外键 -> Chunk |
| retrieval_method | enum | 检索方法 | vector/bm25 |
| similarity_score | float | 相似度分数 | 范围 [0, 1] |
| rank | integer | 在该方法中的排名 | >= 1 |

### FusedResult

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| result_id | string (UUID) | 结果唯一标识 | 主键 |
| chunk_id | string (UUID) | Chunk ID | 外键 -> Chunk |
| fused_score | float | RRF 融合分数 | >= 0 |
| vector_rank | integer | 向量检索排名 | 可选 |
| bm25_rank | integer | BM25 排名 | 可选 |
| rank | integer | 最终融合排名 | >= 1 |

### Citation

| 字段 | 类型 | 说明 | 约束 |
|------|------|------|------|
| citation_id | string (UUID) | 引用唯一标识 | 主键 |
| answer_segment | string | 被引用的答案片段 | 非空 |
| chunk_id | string (UUID) | 源 Chunk ID | 外键 -> Chunk |
| doc_id | string (UUID) | 源文档 ID | 外键 -> Document |
| h1_title | string | 源文档主标题 | 从 Chunk 继承 |
| h2_title | string | 源 Chunk 副标题 | 从 Chunk 继承 |
| excerpt | string | 原文摘录 | 原始文本片段 |

## Relationships

```
Document (1) ──< Chunk (N)
Chunk (1) ──< RetrievalResult (N)
Chunk (1) ──< FusedResult (N)
Chunk (1) ──< Citation (N)
Query (1) ──< RetrievalResult (N)
```

## State Machines

### Document Lifecycle

```
[pending] ──> [indexing] ──> [indexed]
                │
                └──> [failed]
```

## Indexes

### Qdrant Collection (chunks)
- 向量字段: embedding (1536 维, Cosine)
- Payload: doc_id, h2_title, chunk_index

### BM25 Index
- 文档字段: content
- 字段: doc_id, chunk_id

## Validation Rules

1. 文件大小 <= 10MB
2. 仅支持 .md 格式
3. 文档必须有至少一个 H1 标题
4. Chunk 内容非空
5. RRF k 参数固定为 60
