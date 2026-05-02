"""Hybrid RAG 搜索引擎的自定义异常."""

from .constants import MAX_FILE_SIZE_MB


class RAGError(Exception):
    """RAG 错误的基类异常."""

    error_code: str = "RAG-000"

    def __init__(self, message: str, details: str = ""):
        self.message = message
        self.details = details
        super().__init__(f"[{self.error_code}] {message}")


class FileFormatError(RAGError):
    """文件格式不支持时抛出."""

    error_code = "RAG-100"

    def __init__(self, file_path: str, supported_formats: list[str] = None):
        formats = supported_formats or [".md"]
        super().__init__(
            f"不支持的文件格式: {file_path}",
            f"支持的格式: {', '.join(formats)}",
        )


class FileSizeError(RAGError):
    """文件超过大小限制时抛出."""

    error_code = "RAG-101"

    def __init__(self, file_path: str, file_size: int, max_size: int):
        super().__init__(
            f"文件过大: {file_path}",
            f"大小: {file_size / 1024 / 1024:.2f}MB, 限制: {MAX_FILE_SIZE_MB}MB",
        )
        self.file_size = file_size
        self.max_size = max_size


class ParseError(RAGError):
    """文档解析失败时抛出."""

    error_code = "RAG-102"

    def __init__(self, file_path: str, reason: str):
        super().__init__(f"解析文档失败: {file_path}", reason)


class IndexError(RAGError):
    """索引操作失败时抛出."""

    error_code = "RAG-103"

    def __init__(self, operation: str, reason: str):
        super().__init__(f"索引操作失败: {operation}", reason)


class QdrantConnectionError(RAGError):
    """Qdrant 连接失败时抛出."""

    error_code = "RAG-001"

    def __init__(self, reason: str = ""):
        fallback_msg = "将回退到仅 BM25 搜索" if not reason else reason
        super().__init__(
            "Qdrant 连接失败", f"{fallback_msg}。将回退到仅 BM25 搜索。"
        )


class BM25IndexError(RAGError):
    """BM25 索引失败时抛出."""

    error_code = "RAG-002"

    def __init__(self, reason: str = ""):
        fallback_msg = "将回退到仅向量搜索" if not reason else reason
        super().__init__(
            "BM25 索引失败", f"{fallback_msg}。将回退到仅向量搜索。"
        )


class EmptyIndexError(RAGError):
    """搜索索引为空时抛出."""

    error_code = "RAG-003"

    def __init__(self):
        super().__init__(
            "搜索索引为空",
            "请先上传文档再进行搜索",
        )


class EmbeddingError(RAGError):
    """嵌入生成失败时抛出."""

    error_code = "RAG-004"

    def __init__(self, reason: str):
        super().__init__("生成嵌入向量失败", reason)
