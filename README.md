# agent-proto

基于2026年1月31日版本的[skills-agent-proto](https://github.com/NanmiCoder/skills-agent-proto)二次开发的通用 Agent，包含skills-agent-proto的所有功能，并新增了RAG模式，记忆系统，上下文工程。

## 特性

- **Skills 三层加载**: Level 1 元数据注入 → Level 2 指令加载 → Level 3 脚本执行
- **Extended Thinking**: 实时显示模型思考过程
- **流式输出**: Token 级实时响应，工具调用可视化
- **Hybrid RAG**: Qdrant 向量搜索 + BM25 全文搜索，RRF 融合检索
- **RAG 模式**: 知识库问答，支持文档上传、引用标注
- **Web Demo**: React + FastAPI + SSE 实时交互
- **记忆系统**: 短期记忆 + 长期记忆，支持记忆提取、降级、遗忘策略
- **短期记忆压缩**: 两层压缩机制（微压缩 + 全压缩），基于 token 使用率自动触发
- **上下文工程**: 动态系统提示词、记忆注入、工具访问记忆

## 快速开始

### 1. 安装

```bash
uv sync
```

### 2. 配置

创建 `.env` 文件：

```bash
# AUTH_TOKEN (api key)
ANTHROPIC_AUTH_TOKEN=

# 自定义 API Base URL（用于代理或自定义端点）
ANTHROPIC_BASE_URL=

# 默认使用的模型（可选值: claude-sonnet-4-20250514, claude-opus-4-20250514 等）
CLAUDE_MODEL=

# 最大对话轮数限制
MAX_TURNS=20

# 权限模式 (default, acceptEdits, bypassPermissions)
PERMISSION_MODE=bypassPermissions

# ==================== Hybrid RAG 配置 ====================

# Qdrant 向量数据库地址
QDRANT_HOST=192.168.237.134
QDRANT_PORT=6333
QDRANT_COLLECTION=hybrid_rag_chunks

# BM25 索引目录
BM25_INDEX_DIR=./bm25_index

# 日志级别 (DEBUG, INFO, WARNING, ERROR)
LOG_LEVEL=INFO

# 嵌入模型配置
EMBEDDING_MODEL=qwen3-embedding:0.6b
EMBEDDING_BATCH_SIZE=1024
EMBEDDING_DEVICE=cpu
EMBEDDING_PROVIDER=ollama

# Ollama 服务地址
OLLAMA_HOST=http://localhost:11434
```

### 3. 运行

```bash
# 交互式模式（推荐）
uv run langchain-skills
```

### 交互式命令

| 命令 | 说明 |
|------|------|
| `/exit` | 退出程序 |
| `/rag` | 进入 RAG 模式 |
| `/skills` | 列出发现的 Skills |
| `/prompt` | 显示当前 System Prompt |
| `/help` | 显示帮助 |

### RAG 模式命令

进入 RAG 模式后（`/rag`）：

| 命令 | 说明 |
|------|------|
| `<查询内容>` | 执行混合搜索并生成带引用的答案 |
| `/upload <path>` | 上传 Markdown 文件到知识库 |
| `/stats` | 查看索引统计信息 |
| `/back` | 退出 RAG 模式 |
| `/help` | 显示 RAG 帮助 |

## Skills 三层加载机制

| 层级 | 时机 | Token 消耗 | 内容 |
|------|------|------------|------|
| **Level 1** | 启动时 | ~100/Skill | YAML frontmatter (name, description) |
| **Level 2** | 触发时 | <5000 | SKILL.md 完整指令 |
| **Level 3** | 执行时 | 仅输出 | 脚本执行结果（代码不进上下文） |

### Level 1: 启动时 - 元数据注入

```
✓ Discovered 6 skills
  - news-extractor
  - web-design-guidelines
  - tornado-erp-module-dev
  ...
```

Skills 的 name + description 注入 system prompt，模型知道有哪些能力可用。

### Level 2: 请求匹配时 - 指令加载

```
You: 总结这篇文章 https://mp.weixin.qq.com/s/xxx

● load_skill(news-extractor)
  └ Skill loaded: news-extractor
```

用户请求匹配 skill 描述后，模型主动调用 `load_skill` 获取完整指令。

### Level 3: 执行时 - 脚本运行

```
● Bash(uv run .../extract_news.py https://mp.weixin.qq.com/s/xxx)
  └ [OK]
    [SUCCESS] Saved: output/xxx.md
```

模型根据指令执行脚本，**脚本代码不进入上下文，只有输出进入**。

## Hybrid RAG

混合检索引擎，结合向量搜索和全文搜索：

```
用户查询
    ↓
Query Rewrite (LLM) → 多个查询变体
    ↓
┌──────────────┐  ┌──────────────┐
│ 向量搜索      │  │ BM25 搜索     │
│ (Qdrant HNSW)│  │ (rank-bm25)  │
└──────────────┘  └──────────────┘
    ↓                  ↓
         RRF 融合 (k=60)
              ↓
    答案生成 (LLM) + 引用标注
```

### RAG 使用示例

![img.png](docs/images/rag01.png)

![img.png](docs/images/rag02.png)

![img.png](docs/images/rag03.png)

### RAG 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `QDRANT_HOST` | localhost | Qdrant 服务地址 |
| `QDRANT_PORT` | 6333 | Qdrant 服务端口 |
| `QDRANT_COLLECTION` | hybrid_rag_chunks | 集合名称 |
| `EMBEDDING_MODEL` | sentence-transformers/all-MiniLM-L6-v2 | 嵌入模型 |

## 记忆系统

提供对话上下文记忆功能，支持短期记忆和长期记忆，以及两层压缩机制。

### 架构

```
┌─────────────────────────────────────────────────────────┐
│                   MemoryManager                          │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│  │ ShortTerm   │  │  LongTerm   │  │  Forgetting  │    │
│  │  Memory     │  │  Memory     │  │  Strategy    │    │
│  │ (进程内存)   │  │ (SQLite)    │  │ (混合策略)   │    │
│  └─────────────┘  └─────────────┘  └─────────────┘    │
│  ┌─────────────────────────────────────────────────┐   │
│  │           MemoryExtractorAgent (LLM)            │   │
│  │  从对话中提取摘要、偏好、事实到长期记忆           │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### 两层压缩机制

短期记忆支持基于 token 使用率的自动压缩：

```
add_message() → 检查 token 使用率
  ├─ >= 40% → 微压缩 (micro compress)
  │   ├─ MemoryExtractorAgent 提取记忆到长期存储
  │   └─ 压缩旧工具结果为简短摘要
  └─ >= 80% → 全压缩 (full compress)
      ├─ MemoryExtractorAgent 提取记忆到长期存储
      └─ 将旧对话段压缩为摘要段
```

| 压缩类型 | 触发条件 | 压缩策略 | 保留消息 |
|----------|----------|----------|----------|
| **微压缩** | token >= 40% | 将旧 tool_call/tool_result 替换为摘要 | 最近 30% 消息 |
| **全压缩** | token >= 80% | 将旧对话段压缩为单条摘要 | 最近 40% 消息 |

### 功能

| 功能 | 描述 |
|------|------|
| **短期记忆** | 基于进程内存的会话级记忆，支持 user/assistant/tool_call/tool_result/system 消息 |
| **长期记忆** | 基于 SQLite 的持久化记忆，支持跨会话保留 |
| **记忆提取** | 自动提取对话摘要、用户偏好、重要事实 |
| **记忆降级** | 新会话开始时加载相关长期记忆 |
| **遗忘策略** | 混合策略（时间衰减 + 访问频率 + 重要性评分） |
| **微压缩** | token >= 40% 时压缩旧工具结果 |
| **全压缩** | token >= 80% 时将旧对话段压缩为摘要 |
| **LLM 提取** | MemoryExtractorAgent 使用 LLM 智能提取记忆 |

### 使用示例

```python
from langchain_skills import LangChainSkillsAgent

# 创建带记忆的Agent
agent = LangChainSkillsAgent(enable_memory=True)

# 对话（自动记忆）
result = agent.invoke("我喜欢Python", thread_id="session-1")
result = agent.invoke("请用我常用的语言回复", thread_id="session-1")

# 结束会话（触发记忆提取）
agent.end_session("session-1")

# 查看统计
stats = agent.get_memory_stats()

# 应用遗忘策略
forgotten = agent.apply_forgetting()
```

### 记忆环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MEMORY_DB_PATH` | ./memory.db | SQLite 数据库路径 |
| `MEMORY_MAX_MESSAGES` | 50 | 短期记忆最大消息数 |
| `MEMORY_MAX_TOKENS` | 10000 | 短期记忆最大 token 数 |
| `MEMORY_MICRO_COMPRESS_THRESHOLD` | 0.4 | 微压缩触发阈值（token 使用率） |
| `MEMORY_FULL_COMPRESS_THRESHOLD` | 0.8 | 全压缩触发阈值（token 使用率） |
| `MEMORY_DECAY_RATE` | 0.1 | 时间衰减率 |
| `MEMORY_MAX_AGE_DAYS` | 30 | 最大保留天数 |
| `MEMORY_AUTO_EXTRACT` | true | 是否自动提取 |
| `MEMORY_EXTRACT_THRESHOLD` | 10 | 提取阈值（消息数） |
| `MEMORY_EXTRACTOR_API_KEY` | - | 提取 Agent API Key（默认使用主 Agent 的 key） |
| `MEMORY_EXTRACTOR_BASE_URL` | - | 提取 Agent API 代理地址 |
| `MEMORY_EXTRACTOR_MODEL` | claude-haiku-4-5-20250414 | 提取 Agent 使用的模型 |
| `MEMORY_EXTRACTOR_ENABLED` | true | 是否启用提取 Agent |

## 上下文工程

统一管理提示词、记忆、工具，动态构建上下文。

### 架构

```
┌─────────────────────────────────────────────────────────┐
│                   ContextManager                        │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│  │ PromptBuilder│  │ MemoryManager│  │   Tools     │    │
│  │  (动态提示词) │  │  (记忆注入)   │  │ (读写记忆)  │    │
│  └─────────────┘  └─────────────┘  └─────────────┘    │
├─────────────────────────────────────────────────────────┤
│  build_context(session_id, user_message) → Context      │
└─────────────────────────────────────────────────────────┘
```

### 功能

| 功能 | 描述 |
|------|------|
| **动态系统提示词** | 每次调用时构建，包含记忆摘要 |
| **记忆注入** | 将相关长期记忆注入到消息列表 |
| **工具访问记忆** | `search_memory` 和 `save_memory` 工具 |

### 工具

| 工具 | 描述 |
|------|------|
| `search_memory(query, memory_type)` | 搜索历史记忆 |
| `save_memory(content, memory_type, importance)` | 保存记忆 |

### 使用示例

```python
from langchain_skills import LangChainSkillsAgent, ContextConfig

# 创建带上下文工程的Agent
config = ContextConfig(
    enable_memory_injection=True,
    max_memory_tokens=2000,
)
agent = LangChainSkillsAgent(enable_memory=True, context_config=config)

# 对话（自动注入记忆）
result = agent.invoke("我喜欢Python", thread_id="session-1")
```

### 上下文环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `CONTEXT_ENABLE_MEMORY_INJECTION` | true | 是否注入记忆 |
| `CONTEXT_MAX_MEMORY_TOKENS` | 2000 | 记忆最大token数 |


## 项目结构

```
src/langchain_skills/
├── agent.py              # Agent 核心 (Extended Thinking, RAG 模式切换)
├── cli.py                # CLI 入口 (流式输出, 命令路由)
├── tools.py              # 工具定义 (load_skill, bash, read_file, write_file, search_memory, save_memory)
├── skill_loader.py       # Skills 发现和 YAML frontmatter 解析
├── web_api.py            # FastAPI Web API
├── stream/               # 流式处理模块
│   ├── emitter.py        # 事件发射器
│   ├── tracker.py        # 工具调用追踪（增量 JSON）
│   ├── formatter.py      # 结果格式化
│   └── utils.py          # 工具函数
├── memory/               # 记忆系统模块
│   ├── models.py         # 数据模型 (Memory, Message, SessionMetadata)
│   ├── config.py         # 配置管理
│   ├── short_term.py     # 短期记忆 (进程内存，支持两层压缩)
│   ├── long_term.py      # 长期记忆 (SQLite)
│   ├── extractor_agent.py # 记忆提取 Agent (LLM 驱动)
│   └── memory_manager.py # 记忆管理器 (核心协调器)
├── context/              # 上下文工程模块
│   ├── types.py          # 数据类型定义
│   ├── prompt.py         # 系统提示词管理
│   └── manager.py        # 上下文管理器
└── rag/                  # Hybrid RAG 模块
    ├── pipeline.py       # RAG Pipeline 编排
    ├── chunker.py        # Markdown H2 切块器
    ├── vector_store.py   # Qdrant HNSW 向量存储
    ├── bm25_search.py    # BM25 全文搜索
    ├── fusion.py         # RRF 融合算法
    ├── query_rewrite.py  # 查询改写
    ├── citation.py       # 引用追踪
    ├── answer_generator.py # 答案生成
    ├── uploader.py       # 文档上传
    ├── config.py         # 配置管理
    ├── models.py         # 数据模型
    ├── constants.py      # 常量
    └── exceptions.py     # 自定义异常

.claude/skills/           # 示例 Skills
├── news-extractor/       # 新闻提取 Skill（含脚本和爬虫）

tests/
├── test_stream.py        # 流式处理测试
├── test_cli.py           # CLI 测试
├── test_tools.py         # 工具测试
├── unit/                 # 单元测试
│   ├── test_chunker.py
│   ├── test_fusion.py
│   ├── test_citation.py
│   ├── test_memory.py    # 记忆系统测试
│   ├── test_compression.py # 两层压缩机制测试
│   └── test_context.py   # 上下文工程测试
└── integration/          # 集成测试
    └── test_rag_pipeline.py
```

## 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `ANTHROPIC_API_KEY` | Anthropic API Key | - |
| `ANTHROPIC_AUTH_TOKEN` | 第三方代理 Token | - |
| `ANTHROPIC_BASE_URL` | API 代理地址 | 官方 API |
| `CLAUDE_MODEL` | 模型名称 | claude-sonnet-4-5-20250929 |
| `MAX_TOKENS` | 最大 tokens | 16000 |
| `SKILLS_DEBUG` | 调试模式 | false |
| `MEMORY_DB_PATH` | SQLite 数据库路径 | ./memory.db |
| `MEMORY_MAX_MESSAGES` | 短期记忆最大消息数 | 50 |
| `MEMORY_MAX_TOKENS` | 短期记忆最大 token 数 | 10000 |
| `MEMORY_MICRO_COMPRESS_THRESHOLD` | 微压缩触发阈值 | 0.4 |
| `MEMORY_FULL_COMPRESS_THRESHOLD` | 全压缩触发阈值 | 0.8 |
| `MEMORY_DECAY_RATE` | 时间衰减率 | 0.1 |
| `MEMORY_MAX_AGE_DAYS` | 最大保留天数 | 30 |
| `MEMORY_AUTO_EXTRACT` | 是否自动提取 | true |
| `MEMORY_EXTRACT_THRESHOLD` | 提取阈值（消息数） | 10 |
| `MEMORY_EXTRACTOR_API_KEY` | 提取 Agent API Key | - |
| `MEMORY_EXTRACTOR_BASE_URL` | 提取 Agent API 代理地址 | - |
| `MEMORY_EXTRACTOR_MODEL` | 提取 Agent 模型 | claude-haiku-4-5-20250414 |
| `MEMORY_EXTRACTOR_ENABLED` | 是否启用提取 Agent | true |

## 参考文档

- [docs/skill_introduce.md](./docs/skill_introduce.md) - Skills 详细介绍
- [docs/langchain_agent_skill.md](./docs/langchain_agent_skill.md) - LangChain 实现说明

## License

MIT
