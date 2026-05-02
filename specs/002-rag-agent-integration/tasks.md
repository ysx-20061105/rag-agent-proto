# Tasks: RAG Agent Integration

**Input**: Design documents from `/specs/002-rag-agent-integration/`
**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/cli-commands.md

**Tests**: Not explicitly requested in spec. No test tasks generated.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story. Since all changes are in a single file (`cli.py`), tasks within a story are sequential.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: 理解现有代码结构，准备集成环境

- [x] T001 阅读 `src/langchain_skills/cli.py` 现有 `cmd_interactive()` 函数，理解 REPL 循环结构和命令分发逻辑
- [x] T002 阅读 `src/langchain_skills/rag/pipeline.py` 的 `HybridRAGPipeline` 接口（`search_and_answer`, `upload`, `get_stats` 签名）
- [x] T003 阅读 `src/langchain_skills/rag/exceptions.py` 异常层次结构（`RAGError` 基类及子类）
- [x] T004 确认 `from langchain_skills.rag import HybridRAGPipeline, Answer, UploadResult, RAGError` 导入路径可用

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: 在 `cli.py` 中添加 RAG 相关的导入和基础框架

**CRITICAL**: User story 实现必须在此阶段完成后开始

- [x] T005 在 `cli.py` 顶部添加 RAG 模块导入：`from .rag import HybridRAGPipeline, Answer, UploadResult, RAGError` 以及异常子类
- [x] T006 在 `cmd_interactive()` 函数开始处添加 `rag_mode = False` 状态变量和 `rag_pipeline = None` 管道变量
- [x] T007 在 REPL 循环中 `/help` 命令分支之后，添加 RAG 模式命令分发的 `if rag_mode:` 框架骨架（空实现），以及 Agent 模式下的 `/rag` 入口分支骨架

**Checkpoint**: RAG 模式框架就位，可以开始实现具体用户故事

---

## Phase 3: User Story 1 - 进入 RAG 模式并执行搜索 (Priority: P1) MVP

**Goal**: 用户输入 `/rag` 进入 RAG 模式，输入自然语言查询执行混合搜索并显示带引用的答案，输入 `/back` 或 `/exit` 退出 RAG 模式。

**Independent Test**: 在 CLI 交互模式输入 `/rag` 确认提示符切换；输入查询确认返回搜索结果和引用来源；输入 `/back` 确认回到 Agent 模式。

### Implementation for User Story 1

- [x] T008 [US1] 实现 `/rag` 命令入口：在 Agent 模式分支中添加 `/rag` 处理，懒加载创建 `HybridRAGPipeline()` 实例赋值给 `rag_pipeline`，设置 `rag_mode = True`，切换提示符为 `RAG: `，显示确认消息 → `src/langchain_skills/cli.py`
- [x] T009 [US1] 实现 RAG 模式搜索：在 `if rag_mode:` 分支中，非命令文本调用 `rag_pipeline.search_and_answer(query, include_citations=True)`，渲染 `Answer.text` 为 Markdown，渲染 `Answer.sources` 为编号引用列表 → `src/langchain_skills/cli.py`
- [x] T010 [US1] 实现 RAG 搜索异常处理：捕获 `RAGError` 基类，根据 `error_code` 显示对应中文提示（RAG-001 连接失败、RAG-003 索引为空等） → `src/langchain_skills/cli.py`
- [x] T011 [US1] 实现 `/back` 命令：RAG 模式下 `/back` 设置 `rag_mode = False`，提示符恢复 `You: `，显示退出消息 → `src/langchain_skills/cli.py`
- [x] T012 [US1] 实现 `/exit` 命令在 RAG 模式下的行为：RAG 模式下 `/exit` 退出程序（与 Agent 模式一致） → `src/langchain_skills/cli.py`
- [x] T013 [US1] 实现 Agent 模式命令在 RAG 模式下的拦截：`/skills`、`/prompt` 在 RAG 模式下不执行，提示"当前处于 RAG 模式，使用 /back 返回 Agent 模式" → `src/langchain_skills/cli.py`

**Checkpoint**: User Story 1 完成 — 用户可以进入 RAG 模式、执行搜索、查看引用、退出 RAG 模式

---

## Phase 4: User Story 2 - RAG 模式下上传 Markdown 文档 (Priority: P2)

**Goal**: 用户在 RAG 模式中输入 `/update <file_path>` 上传 Markdown 文件到知识库。

**Independent Test**: 在 RAG 模式中输入 `/update CLAUDE.md`，确认上传成功并显示切块数量。

### Implementation for User Story 2

- [x] T014 [US2] 实现 `/update` 命令参数解析：提取 `/update` 后的文件路径，空参数时提示"请指定文件路径: /update <file_path>" → `src/langchain_skills/cli.py`
- [x] T015 [US2] 实现 `/update` 文件预验证：检查文件存在性和 .md 扩展名，不满足时显示中文错误提示 → `src/langchain_skills/cli.py`
- [x] T016 [US2] 实现 `/update` 上传逻辑：调用 `rag_pipeline.upload(file_path)`，根据 `UploadResult.status` 显示成功或失败信息（doc_id, h1_title, chunk_count 或 error） → `src/langchain_skills/cli.py`
- [x] T017 [US2] 实现 `/update` 异常处理：捕获 `FileFormatError`（RAG-100）、`FileSizeError`（RAG-101）、`ParseError`（RAG-102）、`IndexError`（RAG-103），显示对应错误码和中文提示 → `src/langchain_skills/cli.py`

**Checkpoint**: User Story 2 完成 — 用户可以在 RAG 模式上传 Markdown 文档

---

## Phase 5: User Story 3 - RAG 模式状态管理和帮助 (Priority: P3)

**Goal**: 用户在 RAG 模式中可以查看帮助、查看索引统计。

**Independent Test**: 在 RAG 模式中输入 `/help` 确认显示 RAG 模式专用帮助；输入 `/stats` 确认显示索引统计。

### Implementation for User Story 3

- [x] T018 [US3] 实现 RAG 模式 `/help` 命令：显示 RAG 模式可用命令列表（查询、/update、/stats、/help、/back、/exit） → `src/langchain_skills/cli.py`
- [x] T019 [US3] 实现 `/stats` 命令：调用 `rag_pipeline.get_stats()`，格式化显示向量数量、BM25 文档数、Qdrant 地址、集合名称 → `src/langchain_skills/cli.py`
- [x] T020 [US3] 更新 Agent 模式 `/help` 的输出：在现有帮助文本中添加 `/rag` 命令说明 → `src/langchain_skills/cli.py`

**Checkpoint**: User Story 3 完成 — RAG 模式具备完整的帮助和状态管理功能

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: 整体打磨和一致性检查

- [x] T021 验证 RAG 模式下提示符从 `You: ` 正确切换为 `RAG: `，退出后恢复 → `src/langchain_skills/cli.py`
- [x] T022 验证所有 RAG 操作（搜索、上传、统计）在 Qdrant 不可达时返回友好的中文错误提示而非 Python 异常堆栈
- [x] T023 验证 prompt_toolkit 历史记录在 Agent 模式和 RAG 模式间正确共享（用户在 RAG 模式的查询可被上下键回忆）
- [ ] T024 运行 `uv run langchain-skills --interactive` 手动执行 `quickstart.md` 中的全部验收场景

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: 无依赖 — 可立即开始（阅读理解阶段）
- **Foundational (Phase 2)**: 依赖 Phase 1 完成 — 阻塞所有用户故事
- **User Story 1 (Phase 3)**: 依赖 Phase 2 完成 — 核心 MVP
- **User Story 2 (Phase 4)**: 依赖 Phase 2 完成，但实现上需要 RAG 模式框架（Phase 3 的 T008）已就位
- **User Story 3 (Phase 5)**: 依赖 Phase 2 完成，但实现上需要 RAG 模式框架（Phase 3 的 T008）已就位
- **Polish (Phase 6)**: 依赖所有用户故事完成

### User Story Dependencies

- **US1 (P1)**: 无跨故事依赖 — 核心模式切换和搜索
- **US2 (P2)**: 依赖 US1 的 RAG 模式框架（`rag_mode` 变量和 `rag_pipeline` 实例）就位
- **US3 (P3)**: 依赖 US1 的 RAG 模式框架就位

### Within Each User Story

- US1: T008（/rag 入口）→ T009（搜索）→ T010（异常处理）→ T011（/back）→ T012（/exit）→ T013（命令拦截）
- US2: T014（参数解析）→ T015（预验证）→ T016（上传）→ T017（异常处理）
- US3: T018（/help）→ T019（/stats）→ T020（更新 Agent 帮助）

### Parallel Opportunities

由于所有修改都在 `cli.py` 单个文件内，任务间存在文件竞争，因此：
- Phase 1 的阅读任务（T001-T004）可视为并行理解阶段
- Phase 2 的 T005-T007 必须顺序执行（同一文件的连续修改）
- 各 User Story 内的任务必须顺序执行
- Phase 6 的验证任务（T021-T023）可并行执行

---

## Parallel Example: Phase 1 (Setup/阅读)

```bash
# 阅读阶段可以并行理解多个模块：
Task: "阅读 cli.py 的 cmd_interactive() 结构"
Task: "阅读 rag/pipeline.py 的 HybridRAGPipeline 接口"
Task: "阅读 rag/exceptions.py 的异常层次"
Task: "确认导入路径可用"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. 完成 Phase 1: Setup（阅读理解）
2. 完成 Phase 2: Foundational（导入和框架）
3. 完成 Phase 3: User Story 1（/rag + 搜索 + /back）
4. **STOP and VALIDATE**: 手动测试 User Story 1 — `/rag` → 查询 → `/back`
5. 可演示/交付

### Incremental Delivery

1. 完成 Setup + Foundational → 框架就位
2. 添加 US1 → 手动测试 → 可演示（MVP!）
3. 添加 US2 → 手动测试 → 可演示
4. 添加 US3 → 手动测试 → 可演示
5. 每个故事独立增加价值

### Single Developer Strategy

由于所有修改在 `cli.py` 单文件内：

1. 阅读理解现有代码（Phase 1）
2. 搭建框架骨架（Phase 2）
3. 实现核心搜索（Phase 3 — US1）
4. 添加上传（Phase 4 — US2）
5. 添加帮助和统计（Phase 5 — US3）
6. 全面验证（Phase 6）

---

## Notes

- [P] tasks = 不同文件，无依赖
- [Story] 标签将任务映射到具体用户故事
- 所有修改集中在 `src/langchain_skills/cli.py` 单文件
- `agent.py`、`tools.py`、`rag/` 模块均为只读调用，不修改
- Pipeline 实例懒加载：首次 `/rag` 时创建
- 使用 `RAGError` 基类统一捕获异常，按 `error_code` 映射中文提示
- Commit after each task or logical group
