# rag-agent-proto  

基于2026年1月31日版本的[skills-agent-proto](https://github.com/NanmiCoder/skills-agent-proto)二次开发的 RAG Agent，包含skills-agent-proto的所有功能，并新增了RAG模式。

## 特性

- **Skills 三层加载**: Level 1 元数据注入 → Level 2 指令加载 → Level 3 脚本执行
- **Extended Thinking**: 实时显示模型思考过程
- **流式输出**: Token 级实时响应，工具调用可视化
- **Hybrid RAG**: Qdrant 向量搜索 + BM25 全文搜索，RRF 融合检索
- **RAG 模式**: 知识库问答，支持文档上传、引用标注
- **Web Demo**: React + FastAPI + SSE 实时交互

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


## 项目结构

```
src/langchain_skills/
├── agent.py              # Agent 核心 (Extended Thinking, RAG 模式切换)
├── cli.py                # CLI 入口 (流式输出, 命令路由)
├── tools.py              # 工具定义 (load_skill, bash, read_file, write_file, ...)
├── skill_loader.py       # Skills 发现和 YAML frontmatter 解析
├── web_api.py            # FastAPI Web API
├── stream/               # 流式处理模块
│   ├── emitter.py        # 事件发射器
│   ├── tracker.py        # 工具调用追踪（增量 JSON）
│   ├── formatter.py      # 结果格式化
│   └── utils.py          # 工具函数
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
├── unit/                 # RAG 单元测试
│   ├── test_chunker.py
│   ├── test_fusion.py
│   └── test_citation.py
└── integration/          # RAG 集成测试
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

## 参考文档

- [docs/skill_introduce.md](./docs/skill_introduce.md) - Skills 详细介绍
- [docs/langchain_agent_skill.md](./docs/langchain_agent_skill.md) - LangChain 实现说明

## License

MIT
