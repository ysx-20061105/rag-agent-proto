# Implementation Plan: Hybrid RAG Search Engine

**Branch**: `001-hybrid-rag-qdrant` | **Date**: 2026-04-30 | **Spec**: [spec.md](./spec.md)

## Summary

实现一个混合 RAG 搜索引擎，结合 Qdrant 向量存储（HNSW 索引）和 BM25 全文搜索，通过 RRF 融合算法（k=60）实现双路检索融合。支持 Markdown 文档上传、基于 H2 标题的智能切块（50 字符重叠）、Query Rewrite 模块、引用溯源机制。

## Technical Context

**Language/Version**: Python 3.11+
**Primary Dependencies**: qdrant-client, rank-bm25, sentence-transformers/openai-embeddings, langchain, anthropic
**Storage**: Qdrant (向量), 文件系统 (BM25 索引)
**Testing**: pytest
**Target Platform**: Linux/macOS/Windows CLI
**Project Type**: CLI 工具 + LangChain Agent 技能
**Performance Goals**: 混合搜索延迟 <2s (10k 文档), 检索精确率 >80%
**Constraints**: 文件大小限制 10MB, 仅支持 Markdown 格式
**Scale/Scope**: 最多 10,000 份文档, 13 项功能需求

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| 原则 | 状态 | 说明 |
|------|------|------|
| 层级 1 技能加载 | ✅ | 作为 LangChain 技能实现，scan_skills 扫描 |
| 层级 2 技能加载 | ✅ | load_skill 工具加载完整指令 |
| 层级 3 技能加载 | ✅ | bash 工具执行脚本 |
| 流式处理架构 | ✅ | 复用 stream/tracker.py 框架 |
| 工具输出格式 | ✅ | 使用 [OK]/[FAILED] 前缀 |

## Project Structure

### Documentation (this feature)

```text
specs/001-hybrid-rag-qdrant/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
│   ├── cli-contract.md  # /upload 命令接口
│   └── rag-api-contract.md  # RAG Pipeline 接口
└── tasks.md             # Phase 2 output (/speckit-tasks)
```

### Source Code (repository root)

```text
rag/
├── __init__.py
├── uploader.py          # /upload 命令实现
├── chunker.py           # Markdown H2 切块器
├── vector_store.py      # Qdrant HNSW 向量存储
├── bm25_search.py       # BM25 全文搜索
├── fusion.py            # RRF 融合算法
├── query_rewrite.py     # Query Rewrite 模块
├── citation.py          # 引用溯源
└── pipeline.py          # RAG Pipeline 编排

rag_skills/
└── hybrid-rag/          # LangChain Skill
    ├── SKILL.md
    └── scripts/
        ├── index.sh     # 索引文档脚本
        └── search.sh    # 搜索脚本

tests/
├── unit/
│   ├── test_chunker.py
│   ├── test_fusion.py
│   └── test_citation.py
└── integration/
    └── test_rag_pipeline.py
```

**Structure Decision**: 采用 `rag/` 模块化结构，复用项目现有架构（agent.py, stream/), LangChain 技能放在 `rag_skills/hybrid-rag/`

## Complexity Tracking

> 无复杂度违规

## Implementation Phases

### Phase 1: 核心模块实现

1. **chunker.py** - Markdown H2 切块器
2. **vector_store.py** - Qdrant HNSW 接口
3. **bm25_search.py** - BM25 全文索引
4. **fusion.py** - RRF 融合算法

### Phase 2: 上层功能实现

5. **uploader.py** - /upload 命令
6. **query_rewrite.py** - Query Rewrite
7. **citation.py** - 引用溯源
8. **pipeline.py** - RAG Pipeline 编排

### Phase 3: 集成与测试

9. **rag_skills/hybrid-rag/** - LangChain Skill
10. 集成测试
11. CLI 集成
