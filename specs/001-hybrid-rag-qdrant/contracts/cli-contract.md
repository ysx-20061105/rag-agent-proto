# CLI Contract: /upload Command

**Feature**: 001-hybrid-rag-qdrant
**Date**: 2026-04-30

## Command Signature

```bash
/upload <file_path>
```

## Arguments

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| file_path | string | 是 | Markdown 文件路径 |

## Behavior

### Success Flow

1. **验证文件存在**
   - 文件不存在 → 返回错误

2. **验证文件格式**
   - 非 .md 文件 → 返回错误: "仅支持 Markdown 格式"

3. **验证文件大小**
   - 文件 > 10MB → 返回错误: "文件大小超过 10MB 限制"

4. **解析 Markdown**
   - 提取 H1 标题作为文档主标题
   - 提取所有 H2 标题及其位置

5. **执行切块**
   - 按 H2 边界切分
   - 每块 50 字符重叠
   - 生成 chunk 元数据

6. **索引文档**
   - 存储到 Qdrant (向量)
   - 存储到 BM25 索引

7. **返回结果**
   ```
   [OK]

   文档已上传并索引
   - 文件: {filename}
   - 标题: {h1_title}
   - Chunk 数量: {chunk_count}
   - 状态: indexed
   ```

### Error Flows

| 错误场景 | 返回格式 |
|----------|----------|
| 文件不存在 | `[FAILED] 文件不存在: {path}` |
| 非 Markdown 格式 | `[FAILED] 仅支持 Markdown 格式` |
| 文件过大 | `[FAILED] 文件大小超过 10MB 限制` |
| 解析失败 | `[FAILED] Markdown 解析失败: {detail}` |
| 索引失败 | `[FAILED] 索引失败: {detail}` |

## Examples

```bash
# 成功上传
/upload ./docs/api-guide.md
[OK]

文档已上传并索引
- 文件: api-guide.md
- 标题: API 开发指南
- Chunk 数量: 5
- 状态: indexed

# 文件格式错误
/upload ./docs/report.pdf
[FAILED] 仅支持 Markdown 格式

# 文件过大
/upload ./docs/big-doc.md
[FAILED] 文件大小超过 10MB 限制
```

## Output Format

遵循项目现有工具输出格式规范:
- 成功: `[OK]` 前缀
- 失败: `[FAILED]` 前缀 + 错误类型 + 详情
