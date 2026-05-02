# Research: Hybrid RAG Search Engine

**Feature**: 001-hybrid-rag-qdrant
**Date**: 2026-04-30

## Technical Decisions

### Decision 1: Qdrant as Vector Store

**选择**: Qdrant
**理由**:
- 支持 HNSW 索引，原生支持 Cosine 和 Dot product 相似度
- 提供 Python 客户端，易于集成
- 支持元数据过滤和 payload 存储
- 轻量级，可本地部署

**替代方案评估**:
- Pinecone: 云服务，本项目需要本地/离线支持
- Weaviate: 功能强大但配置复杂
- Chroma: 轻量但企业级功能有限

### Decision 2: BM25 实现

**选择**: rank-bm25 库
**理由**:
- 成熟稳定的 BM25 实现
- 支持自定义 k1, b 参数
- 纯 Python，易于集成

### Decision 3: Chunk 策略

**选择**: 基于 H2 标题的分块 + 50 字符重叠
**理由**:
- 用户明确要求按二级标题切分
- 50 字符重叠确保上下文连续性
- 不限制固定大小，按内容自然切分

### Decision 4: RRF 融合参数

**选择**: k=60
**理由**:
- 用户明确指定 k=60
- 遵循标准学术文献的跨编码器融合推荐值

### Decision 5: Query Rewrite

**选择**: 基于 LLM 的提示扩展
**理由**:
- 灵活支持多视角扩展
- 可配置具体 LLM 模型
- 符合项目 LangChain 架构

## Dependencies

| 依赖 | 用途 | 版本 |
|------|------|------|
| qdrant-client | 向量存储 | latest |
| rank-bm25 | BM25 算法 | latest |
| langchain | RAG Pipeline | 1.x |
| langchain-anthropic | LLM 调用 | latest |
| anthropic | API 客户端 | latest |

## Key Implementation Notes

### HNSW 配置
- ef_construction: 128 (平衡索引质量和速度)
- m: 16 (HNSW 图的连接数)
- full scan threshold: 10000 (超过此数量时使用 HNSW)

### BM25 参数
- k1: 1.5 (词频饱和度)
- b: 0.75 (文档长度归一化)

### RRF 公式
```
score(doc) = Σ 1/(k + rank(doc))
其中 rank(doc) 是文档在各检索方法中的排名位置
```

### Chunk 算法
1. 解析 Markdown，提取所有 H2 标题及其位置
2. 对于每个相邻 H2 对：
   - 从上一个 H2 末尾取最后 50 字符（重叠）
   - 从下一个 H2 开头取全部内容直到下一个 H2
3. 存储块元数据：(doc_id, h1_title, h2_title, chunk_index, content)
