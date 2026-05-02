# CLI 命令契约

## 进入 RAG 模式

**命令**: `/rag`
**上下文**: Agent 交互模式
**行为**:
1. 懒加载创建 `HybridRAGPipeline()` 实例
2. 切换 `rag_mode = True`
3. 提示符从 `You: ` 变为 `RAG: `
4. 显示确认消息："已进入 RAG 模式。直接输入查询，/update 上传文档，/help 查看帮助"

**输出示例**:
```
 已进入 RAG 模式。直接输入查询，/update 上传文档，/help 查看帮助
```

## RAG 搜索（默认操作）

**命令**: `<任意自然语言文本>`
**上下文**: RAG 模式
**行为**:
1. 调用 `pipeline.search_and_answer(query, include_citations=True)`
2. 渲染 `Answer.text` 为 Markdown
3. 渲染 `Answer.sources` 为编号引用列表
4. 捕获 `RAGError` 显示友好错误消息

**输出示例**:
```
Skills Agent 是一个基于 LangChain 1.0 构建的智能代理系统，它通过三层加载机制
来动态发现和使用专业技能 [1]。系统支持流式输出和扩展思考功能 [2]。

 来源:
  [1] CLAUDE.md - 项目概述
  [2] agent.py - 流式处理架构
```

**无结果输出**:
```
 未找到相关文档。请先使用 /update 上传 Markdown 文件。
```

## 上传文档

**命令**: `/update <file_path>`
**上下文**: RAG 模式
**行为**:
1. 验证参数非空（否则提示"请指定文件路径: /update <file_path>"）
2. 验证文件存在（否则提示"文件不存在: {path}"）
3. 验证 .md 格式（否则提示"仅支持 .md 文件"）
4. 调用 `pipeline.upload(file_path)`
5. 显示上传结果

**输出示例（成功）**:
```
 上传成功: CLAUDE.md
  文档 ID: abc-123-def
  分块数量: 5
```

**输出示例（失败）**:
```
 上传失败: 文件格式错误 (RAG-100)
  仅支持 .md 格式文件
```

## 查看统计

**命令**: `/stats`
**上下文**: RAG 模式
**行为**:
1. 调用 `pipeline.get_stats()`
2. 展示向量数量、BM25 数量、Qdrant 地址、集合名称

**输出示例**:
```
 RAG 索引统计:
  向量数量: 150
  BM25 文档数: 30
  Qdrant 地址: http://localhost:6333
  集合名称: hybrid_rag_chunks
```

## 退出 RAG 模式

**命令**: `/back` 或 `/exit`
**上下文**: RAG 模式
**行为**:
- `/back`: 退出 RAG 模式，回到 Agent 模式，提示符恢复 `You: `
- `/exit`: 退出 RAG 模式后同时退出程序（与 Agent 模式的 `/exit` 行为一致）

**输出示例**:
```
 已退出 RAG 模式，回到 Agent 模式。
```

## RAG 帮助

**命令**: `/help`
**上下文**: RAG 模式
**行为**: 显示 RAG 模式可用命令列表

**输出示例**:
```
 RAG 模式命令:
  <查询内容>       - 执行混合搜索并生成带引用的答案
  /update <path>  - 上传 Markdown 文件到知识库
  /stats          - 查看索引统计信息
  /help           - 显示此帮助
  /back           - 退出 RAG 模式
  /exit           - 退出程序
```

## 错误处理契约

| 异常类型 | 错误码 | 用户提示 |
|---------|--------|---------|
| `QdrantConnectionError` | RAG-001 | "无法连接 Qdrant 服务，请检查 QDRANT_HOST 和 QDRANT_PORT 配置" |
| `BM25IndexError` | RAG-002 | "BM25 索引错误: {details}" |
| `EmptyIndexError` | RAG-003 | "知识库为空，请先使用 /update 上传文档" |
| `EmbeddingError` | RAG-004 | "嵌入模型加载失败，请检查 EMBEDDING_MODEL 配置" |
| `FileFormatError` | RAG-100 | "仅支持 .md 格式文件" |
| `FileSizeError` | RAG-101 | "文件过大: {details}" |
| `ParseError` | RAG-102 | "文档解析失败: {details}" |
| `IndexError` | RAG-103 | "索引操作失败: {details}" |
