# Feature Specification: RAG Agent Integration

**Feature Branch**: `[002-rag-agent-integration]`
**Created**: 2026-05-02
**Status**: Draft
**Input**: User description: "agent.py 中加入 rag 操作，cli.py 输入 /rag 进入 rag 模式，rag 模式中 /update 上传 md 文件，没有命令时执行 search 操作"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - 进入 RAG 模式并执行搜索 (Priority: P1)

用户在交互式 CLI 中输入 `/rag` 进入 RAG 模式，然后直接输入自然语言查询，系统执行混合检索（向量 + BM25）并返回带引用的生成答案。

**Why this priority**: 这是核心功能——让用户能够直接通过 CLI 使用已有的 HybridRAGPipeline 进行知识检索，是最主要的使用场景。

**Independent Test**: 在 CLI 交互模式输入 `/rag`，确认提示符切换；输入 "什么是 Skills Agent"，确认返回搜索结果和引用来源。

**Acceptance Scenarios**:

1. **Given** 用户处于 CLI 交互模式，**When** 输入 `/rag`，**Then** 系统进入 RAG 模式，显示提示符切换和状态提示
2. **Given** 用户处于 RAG 模式，**When** 输入任意自然语言查询，**Then** 系统执行 `search_and_answer` 并显示带引用的答案
3. **Given** 用户处于 RAG 模式且搜索无结果，**When** 输入查询后无匹配文档，**Then** 系统友好提示"未找到相关文档"
4. **Given** 用户处于 RAG 模式，**When** 输入 `/exit` 或 `/back`，**Then** 系统退出 RAG 模式回到 Agent 模式

---

### User Story 2 - RAG 模式下上传 Markdown 文档 (Priority: P2)

用户在 RAG 模式中输入 `/update <file_path>`，系统将指定的 Markdown 文件切块、向量化并索引到 Qdrant 和 BM25 中。

**Why this priority**: 知识库需要持续更新，上传功能是 RAG 模式的必要补充，让用户可以自主管理知识库内容。

**Independent Test**: 在 RAG 模式中输入 `/update docs/example.md`，确认上传成功并显示切块数量。

**Acceptance Scenarios**:

1. **Given** 用户处于 RAG 模式，**When** 输入 `/update path/to/file.md`，**Then** 系统上传文件并显示上传结果（doc_id, h1_title, chunk_count）
2. **Given** 用户处于 RAG 模式，**When** 输入 `/update` 不带参数，**Then** 系统提示需要指定文件路径
3. **Given** 用户处于 RAG 模式，**When** 上传不存在的文件，**Then** 系统显示错误提示"文件不存在"
4. **Given** 用户处于 RAG 模式，**When** 上传非 Markdown 文件，**Then** 系统显示错误提示"仅支持 .md 文件"

---

### User Story 3 - RAG 模式状态管理和帮助 (Priority: P3)

用户在 RAG 模式中可以查看帮助、查看已索引文档统计、退出 RAG 模式回到 Agent 模式。

**Why this priority**: 完善 RAG 模式的用户体验，让用户了解当前状态和可用操作。

**Independent Test**: 在 RAG 模式中输入 `/help`，确认显示 RAG 模式专用帮助信息。

**Acceptance Scenarios**:

1. **Given** 用户处于 RAG 模式，**When** 输入 `/help`，**Then** 系统显示 RAG 模式可用命令列表
2. **Given** 用户处于 RAG 模式，**When** 输入 `/stats`，**Then** 系统显示已索引文档数量和集合信息
3. **Given** 用户处于 Agent 模式，**When** 输入 `/rag` 后再输入 `/back`，**Then** 系统正确切换回 Agent 模式，提示符恢复原样

---

### Edge Cases

- RAG 模式下 Qdrant 服务不可用时，搜索操作应显示明确的连接错误提示
- RAG 模式下 BM25 索引为空时，搜索仍可通过向量搜索返回结果
- 上传文件路径包含空格或特殊字符时应正确处理
- 上传超大文件时应有合理的超时和错误提示
- Agent 模式和 RAG 模式的会话线程 ID 应隔离，避免上下文交叉污染

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: CLI 交互模式 MUST 支持 `/rag` 命令进入 RAG 模式，切换提示符和可用命令集
- **FR-002**: RAG 模式 MUST 支持直接输入自然语言查询，调用 `HybridRAGPipeline.search_and_answer()` 执行混合搜索并返回带引用的答案
- **FR-003**: RAG 模式 MUST 支持 `/update <file_path>` 命令，调用 `DocumentUploader` 上传 Markdown 文件到向量和全文索引
- **FR-004**: RAG 模式 MUST 支持 `/back` 或 `/exit` 命令退出 RAG 模式，回到 Agent 交互模式
- **FR-005**: RAG 模式 MUST 支持 `/help` 命令显示 RAG 模式下的可用操作
- **FR-006**: RAG 模式 MUST 支持 `/stats` 命令显示当前索引统计信息（向量数量、BM25 数量）
- **FR-007**: 搜索结果 MUST 显示来源引用（文档标题、章节标题、摘要片段）
- **FR-008**: Agent 模式下的命令（`/skills`, `/prompt`, `/help`）在 RAG 模式中不可用，应提示用户当前处于 RAG 模式
- **FR-009**: RAG 模式下 Pipeline 实例 SHOULD 懒加载（首次使用时初始化），避免启动时不必要的资源消耗
- **FR-010**: 上传操作 MUST 验证文件路径存在且为 .md 格式，给出清晰的错误提示

### Key Entities *(include if feature involves data)*

- **RAG Mode State**: 表示当前 CLI 是否处于 RAG 模式的布尔状态，控制提示符显示和命令分发
- **HybridRAGPipeline**: 已有的 RAG 管道实例，负责搜索、答案生成、文档管理
- **UploadResult**: 上传结果，包含 doc_id, h1_title, chunk_count, status
- **Answer**: 搜索答案，包含 text, citations, sources

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 用户从 Agent 模式切换到 RAG 模式不超过 1 秒，命令响应无明显延迟
- **SC-002**: 搜索查询在 10 秒内返回带引用的答案（不含网络延迟）
- **SC-003**: 文件上传操作在 30 秒内完成并反馈结果（10MB 以内的 Markdown 文件）
- **SC-004**: 用户可以在一次会话中无缝在 Agent 模式和 RAG 模式之间切换，无上下文丢失
- **SC-005**: 错误场景（Qdrant 不可达、文件不存在、格式错误）100% 返回用户友好的中文错误提示

## Assumptions

- Qdrant 服务已部署并可通过 `QDRANT_HOST:QDRANT_PORT` 访问
- 环境变量（`QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION`, `EMBEDDING_MODEL`）已正确配置
- 用户的 Markdown 文件使用 H2 标题作为分块边界（这是现有 Chunker 的假设）
- RAG 模式复用 Agent 模式的同一 CLI 进程，共享 Rich Console 和 prompt_toolkit Session
- RAG 模式的搜索默认启用查询改写（query rewrite）和引用追踪（citation tracking）
