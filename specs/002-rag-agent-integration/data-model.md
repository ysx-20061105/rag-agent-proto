# Phase 1: Data Model

## CLI 模式状态

此 feature 不引入新数据模型。CLI 模式状态使用简单的局部变量管理：

| 变量 | 类型 | 作用域 | 说明 |
|------|------|--------|------|
| `rag_mode` | `bool` | `cmd_interactive()` 循环 | 当前是否处于 RAG 模式 |
| `rag_pipeline` | `HybridRAGPipeline \| None` | `cmd_interactive()` 函数 | RAG 管道实例（懒加载） |

状态转换：

```
[Agent 模式] --/rag--> [RAG 模式] --/back 或 /exit--> [Agent 模式]
                                |                         |
                                +-- (程序退出) --+--------+
```

## 复用的已有数据模型

以下数据模型从 `langchain_skills.rag` 模块导入使用，不重新定义：

| 模型 | 来源 | 用途 |
|------|------|------|
| `Answer` | `rag.models` | 搜索结果：`text`, `citations`, `sources` |
| `UploadResult` | `rag.models` | 上传结果：`doc_id`, `h1_title`, `chunk_count`, `status` |
| `Citation` | `rag.models` | 引用条目：`h1_title`, `h2_title`, `excerpt`, `source_index` |
| `SourceInfo` | `rag.models` | 来源信息：`index`, `h1_title`, `h2_title`, `excerpt` |
| `RAGError` | `rag.exceptions` | 异常基类：捕获后展示 `message` |

## 命令分发逻辑

```
用户输入
  ↓
rag_mode == True?
  ├─ 是 → RAG 命令分发
  │       ├─ /back, /exit → rag_mode = False
  │       ├─ /update <path> → pipeline.upload(path)
  │       ├─ /stats → pipeline.get_stats()
  │       ├─ /help → 显示 RAG 帮助
  │       └─ 其他文本 → pipeline.search_and_answer(text)
  │
  └─ 否 → Agent 命令分发（现有逻辑）
          ├─ /rag → rag_mode = True, 初始化 pipeline
          └─ ... (现有命令)
```
