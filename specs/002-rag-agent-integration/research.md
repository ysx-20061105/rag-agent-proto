# Phase 0: Research

## Decision 1: CLI 模式切换机制

**Decision**: 在 `cmd_interactive()` REPL 循环中引入 `rag_mode: bool` 状态变量，通过命令前缀分发实现模式切换。

**Rationale**:
- 最简实现：一个布尔变量 + if/elif 分支，无需引入状态机框架
- 现有 REPL 循环已经是命令分发结构（`/exit`, `/skills`, `/prompt`, `/help`），新增 `/rag` 入口自然扩展
- prompt_toolkit 的 `PromptSession` 支持动态 `message` 参数，可切换提示符文本

**Alternatives considered**:
- 使用类封装 RAG 模式（`RAGMode` class）：过度设计，仅需一个循环内的分支
- 使用子进程隔离 RAG：破坏会话连续性，prompt_toolkit 历史记录无法共享
- 将 RAG 作为 LangChain Agent 的 tool：用户要求 CLI 层直接控制，而非通过 Agent 推理调用

## Decision 2: Pipeline 懒加载

**Decision**: 在首次进入 RAG 模式时创建 `HybridRAGPipeline()` 实例，缓存到 `cmd_interactive()` 的局部变量中。

**Rationale**:
- `HybridRAGPipeline.__init__()` 不执行重量级初始化（`initialize=False` 默认值），仅创建组件引用
- 真正的重量级操作（Qdrant 连接、BM25 索引加载）发生在首次 `search_and_answer()` 或 `upload()` 调用时
- 避免用户不使用 RAG 功能时的资源浪费

**Alternatives considered**:
- 启动时立即初始化：违反 FR-009 懒加载要求
- 使用全局单例：不利于测试和多实例场景

## Decision 3: 搜索结果展示格式

**Decision**: 直接使用 Rich `Panel` + `Markdown` 渲染答案文本，引用来源以编号列表展示在 Panel 下方。

**Rationale**:
- `Answer.text` 已包含 LLM 生成的带 `[1]`, `[2]` 引用标记的 Markdown 文本
- `Answer.sources` 提供 `SourceInfo(index, h1_title, h2_title, excerpt)`，天然适合编号列表展示
- 与现有 CLI 响应面板风格一致（绿色边框 Panel）

**Alternatives considered**:
- 使用 Rich Table 展示引用：表格过重，引用信息简单，编号列表即可
- 不显示引用来源：违反 FR-007

## Decision 4: 异常处理策略

**Decision**: 在 RAG 操作调用处用 try/except 捕获 `RAGError` 基类，提取 `message` 属性显示给用户。

**Rationale**:
- `rag/exceptions.py` 已定义完善的异常层次，每个异常都有 `error_code` 和 `message`
- 捕获基类即可覆盖所有 RAG 异常（Qdrant 连接失败、文件格式错误、索引为空等）
- CLI 层仅做展示，不重试或恢复

**Alternatives considered**:
- 逐个捕获每种异常类型：代码冗余，所有异常的处理方式相同（显示消息）
- 让异常向上传播到 Agent：RAG 模式下不需要 Agent 处理，直接在 CLI 层展示更直接

## Decision 5: Agent 模式命令在 RAG 模式中的处理

**Decision**: RAG 模式下，Agent 专属命令（`/skills`, `/prompt`）不执行，提示用户当前处于 RAG 模式。`/help` 和 `/exit` 在两个模式中均可使用但内容不同。

**Rationale**:
- FR-008 明确要求 RAG 模式下 Agent 命令不可用
- `/help` 根据当前模式显示不同帮助内容
- `/exit` 在 Agent 模式退出程序，在 RAG 模式退出 RAG 回到 Agent 模式
- 新增 `/back` 作为 RAG 模式专用退出命令，语义更清晰
