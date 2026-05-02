# Quick Start: RAG Agent Integration

## 前置条件

1. Qdrant 服务运行中:
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

2. 环境变量配置（`.env` 文件）:
   ```env
   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   QDRANT_COLLECTION=hybrid_rag_chunks
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```

3. 依赖已安装:
   ```bash
   uv sync
   ```

## 快速验证

### 步骤 1: 启动交互模式

```bash
uv run langchain-skills --interactive
```

### 步骤 2: 进入 RAG 模式

```
You: /rag
 已进入 RAG 模式。直接输入查询，/update 上传文档，/help 查看帮助
RAG:
```

### 步骤 3: 上传测试文档

```
RAG: /update docs/test.md
 上传成功: docs/test.md
  文档 ID: xxx-xxx
  分块数量: 3
```

### 步骤 4: 执行搜索

```
RAG: 什么是 Skills Agent
[显示带引用的答案]
```

### 步骤 5: 查看统计

```
RAG: /stats
 RAG 索引统计:
  向量数量: 9
  BM25 文档数: 3
  ...
```

### 步骤 6: 退出 RAG 模式

```
RAG: /back
 已退出 RAG 模式，回到 Agent 模式。
You:
```

## 验收测试

| 场景 | 输入 | 预期结果 |
|------|------|---------|
| 进入 RAG 模式 | `/rag` | 提示符变为 `RAG:`，显示确认消息 |
| 上传文档 | `/update CLAUDE.md` | 显示上传成功，chunk_count > 0 |
| 搜索查询 | `什么是 Skills Agent` | 返回答案 + 引用来源列表 |
| 空知识库搜索 | (无文档时搜索) | 提示"知识库为空" |
| 查看统计 | `/stats` | 显示向量和 BM25 数量 |
| 退出 RAG 模式 | `/back` | 提示符恢复 `You:` |
| 无效上传路径 | `/update nonexistent.md` | 提示"文件不存在" |
| RAG 模式执行 Agent 命令 | `/skills` | 提示"当前处于 RAG 模式" |
