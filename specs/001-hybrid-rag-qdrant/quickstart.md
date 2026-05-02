# Quickstart: Hybrid RAG Search Engine

**Feature**: 001-hybrid-rag-qdrant
**Date**: 2026-04-30

## Installation

```bash
# 安装依赖
uv sync

# 验证安装
uv run python -c "from rag import chunker; print('OK')"
```

## Basic Usage

### 1. 上传文档

```bash
# 上传 Markdown 文档
/upload ./docs/api-guide.md
```

### 2. 混合搜索

```python
from rag.pipeline import HybridRAGPipeline

# 初始化
pipeline = HybridRAGPipeline()

# 搜索
results = pipeline.hybrid_search("API 性能优化方法", top_k=5)

# 查看结果
for r in results:
    print(f"[{r.h2_title}] score={r.fused_score:.3f}")
    print(r.content[:200])
```

### 3. 生成带引用的答案

```python
from rag.citation import CitationTracker

tracker = CitationTracker()
answer = tracker.generate_with_citations(
    query="如何优化 API 延迟?",
    context=results
)

print(answer.text)
# 输出包含 [1], [2] 等引用标记

# 查看引用
for src in answer.sources:
    print(f"[{src.index}] {src.h1_title} / {src.h2_title}")
    print(f"    {src.excerpt[:100]}...")
```

## Configuration

环境变量:

| 变量 | 默认值 | 说明 |
|------|--------|------|
| QDRANT_URL | localhost:6333 | Qdrant 服务地址 |
| QDRANT_COLLECTION | hybrid_rag | 集合名称 |
| EMBEDDING_MODEL | text-embedding-3-small | 嵌入模型 |
| ANTHROPIC_MODEL | claude-sonnet-4-5-20250929 | LLM 模型 |

## Testing

```bash
# 运行单元测试
uv run pytest tests/unit/test_chunker.py -v

# 运行集成测试
uv run pytest tests/integration/test_rag_pipeline.py -v
```

## Project Structure

```
rag/
├── chunker.py      # Markdown H2 切块
├── vector_store.py # Qdrant 接口
├── bm25_search.py  # BM25 搜索
├── fusion.py       # RRF 融合
├── query_rewrite.py # Query 改写
├── citation.py     # 引用追踪
└── pipeline.py     # Pipeline 编排

rag_skills/hybrid-rag/
└── SKILL.md        # LangChain 技能定义
```
