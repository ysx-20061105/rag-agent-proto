# Implementation Plan: RAG Agent Integration

**Branch**: `001-hybrid-rag-qdrant` | **Date**: 2026-05-02 | **Spec**: [spec.md](spec.md)
**Input**: Feature specification from `/specs/002-rag-agent-integration/spec.md`

## Summary

在现有 CLI 交互模式中新增 `/rag` 命令进入 RAG 专属模式。RAG 模式下，用户直接输入自然语言即触发 `HybridRAGPipeline.search_and_answer()` 混合搜索，`/update <path>` 调用 `pipeline.upload()` 上传文档，`/stats` 查看索引统计。复用已有的 `HybridRAGPipeline` 和 `DocumentUploader`，通过 CLI 层的模式状态机实现命令分发，不修改 Agent 核心逻辑。

## Technical Context

**Language/Version**: Python 3.11+
**Primary Dependencies**: prompt_toolkit, Rich, existing `rag` module (`HybridRAGPipeline`, `DocumentUploader`)
**Storage**: Qdrant (HNSW 向量), BM25 (本地文件索引), 由已有 RAG 模块管理
**Testing**: pytest
**Target Platform**: Windows / macOS / Linux (CLI 工具)
**Project Type**: CLI 工具 (LangChain Skills Agent)
**Performance Goals**: 模式切换 < 1s, 搜索返回 < 10s, 上传 < 30s (10MB .md)
**Constraints**: 不修改 Agent 核心 (agent.py/tools.py)，仅在 CLI 层集成；Pipeline 懒加载
**Scale/Scope**: 单用户 CLI，单次会话

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Constitution 未配置（模板占位符），跳过检查。

## Project Structure

### Documentation (this feature)

```text
specs/002-rag-agent-integration/
├── plan.md              # This file (/speckit-plan command output)
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
│   └── cli-commands.md  # CLI 命令契约
└── tasks.md             # Phase 2 output (/speckit-tasks - NOT by /speckit-plan)
```

### Source Code (repository root)

```text
src/langchain_skills/
├── cli.py               # MODIFY: 新增 RAG 模式状态机和命令分发
├── agent.py             # READ ONLY: 理解流式接口，不修改
├── rag/
│   ├── pipeline.py      # READ ONLY: 调用 search_and_answer / upload / get_stats
│   ├── models.py        # READ ONLY: Answer, UploadResult 数据结构
│   ├── exceptions.py    # READ ONLY: 捕获 RAG 异常转换为用户提示
│   └── ...
└── stream/
    └── ...              # READ ONLY: 复用事件流格式
```

**Structure Decision**: 仅修改 `cli.py` 一个文件，添加 RAG 模式状态管理。`agent.py` 和 `rag/` 模块均为只读调用，不修改。

## Phase 0: Research

→ `research.md`

## Phase 1: Design & Contracts

→ `data-model.md`, `contracts/cli-commands.md`, `quickstart.md`
