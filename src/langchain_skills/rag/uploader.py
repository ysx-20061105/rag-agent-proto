"""Hybrid RAG 的文档上传功能."""

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .chunker import MarkdownChunker
from .config import get_config
from .constants import MAX_FILE_SIZE, SUPPORTED_FORMATS
from .exceptions import FileFormatError, FileSizeError, ParseError
from .models import Document, DocumentStatus, UploadResult
from .vector_store import QdrantHNSWStore
from langchain_skills.rag.bm25_search import BM25Search

logger = logging.getLogger(__name__)


class DocumentUploader:
    """处理文档上传和索引."""

    def __init__(
        self,
        vector_store: Optional[QdrantHNSWStore] = None,
        bm25_search: Optional[BM25Search] = None,
        chunker: Optional[MarkdownChunker] = None,
    ):
        """初始化文档上传器.

        Args:
            vector_store: 向量存储实例.
            bm25_search: BM25 搜索实例.
            chunker: Markdown 分块器实例.
        """
        config = get_config()
        self.vector_store = vector_store or QdrantHNSWStore(config.qdrant)
        self.bm25_search = bm25_search or BM25Search(config.bm25)
        self.chunker = chunker or MarkdownChunker()

    def upload_document(self, file_path: str) -> UploadResult:
        """上传并索引 Markdown 文档.

        Args:
            file_path: Markdown 文件路径.

        Returns:
            带有状态和元数据的 UploadResult.
        """
        try:
            # 验证文件
            self._validate_file(file_path)

            # 读取并解析文档
            content, h1_title = self._parse_markdown(file_path)
            file_size = os.path.getsize(file_path)

            # 创建文档记录
            doc_id = str(uuid.uuid4())
            document = Document(
                doc_id=doc_id,
                h1_title=h1_title,
                file_path=file_path,
                file_size=file_size,
                created_at=datetime.now(),
                status=DocumentStatus.INDEXING,
            )

            # 分块文档
            chunks = self.chunker.chunk_document(content, doc_id, file_path)
            document.chunk_count = len(chunks)

            # 向量存储索引
            try:
                embeddings = self.vector_store.embed_texts(
                    [chunk.content for chunk in chunks]
                )
                vector_ids = self.vector_store.add_chunks(chunks, embeddings)

                # 更新块的向量 ID
                for chunk, vector_id in zip(chunks, vector_ids):
                    chunk.vector_id = vector_id

            except Exception as e:
                logger.warning(f"向量索引失败: {e}")

            # BM25 索引
            for chunk in chunks:
                try:
                    self.bm25_search.add_chunk(chunk)
                except Exception as e:
                    logger.warning(f"BM25 索引失败: {e}")

            # 保存 BM25 索引
            try:
                self.bm25_search.save()
            except Exception as e:
                logger.warning(f"保存 BM25 索引失败: {e}")

            document.status = DocumentStatus.INDEXED
            logger.info(
                f"[OK] 已上传: {h1_title} | 块数: {len(chunks)} | 文档 ID: {doc_id}"
            )

            return UploadResult(
                doc_id=doc_id,
                h1_title=h1_title,
                chunk_count=len(chunks),
                status="indexed",
                error=None,
            )

        except FileFormatError as e:
            return UploadResult(
                doc_id="",
                h1_title="",
                chunk_count=0,
                status="failed",
                error=f"[FAILED] {e.message}",
            )
        except FileSizeError as e:
            return UploadResult(
                doc_id="",
                h1_title="",
                chunk_count=0,
                status="failed",
                error=f"[FAILED] {e.message}",
            )
        except ParseError as e:
            return UploadResult(
                doc_id="",
                h1_title="",
                chunk_count=0,
                status="failed",
                error=f"[FAILED] {e.message}",
            )
        except Exception as e:
            logger.error(f"上传失败: {e}")
            return UploadResult(
                doc_id="",
                h1_title="",
                chunk_count=0,
                status="failed",
                error=f"[FAILED] 意外错误: {str(e)}",
            )

    def _validate_file(self, file_path: str) -> None:
        """验证文件格式和大小.

        Args:
            file_path: 文件路径.

        Raises:
            FileFormatError: 如果文件格式不支持.
            FileSizeError: 如果文件超过大小限制.
        """
        path = Path(file_path)

        # 检查存在性
        if not path.exists():
            raise FileNotFoundError(f"文件未找到: {file_path}")

        # 检查格式
        if path.suffix.lower() not in SUPPORTED_FORMATS:
            raise FileFormatError(
                file_path,
                SUPPORTED_FORMATS,
            )

        # 检查大小
        file_size = path.stat().st_size
        if file_size > MAX_FILE_SIZE:
            raise FileSizeError(
                file_path,
                file_size,
                MAX_FILE_SIZE,
            )

    def _parse_markdown(self, file_path: str) -> tuple[str, str]:
        """解析 Markdown 文件并提取内容和 H1 标题.

        Args:
            file_path: Markdown 文件路径.

        Returns:
            (content, h1_title) 元组.

        Raises:
            ParseError: 如果解析失败.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            raise ParseError(file_path, f"读取文件失败: {str(e)}")

        if not content.strip():
            raise ParseError(file_path, "文件为空")

        # 提取 H1 标题
        import re

        h1_pattern = r"^#\s+(.+)$"
        h1_match = re.search(h1_pattern, content, re.MULTILINE)

        if not h1_match:
            raise ParseError(
                file_path,
                "文档必须至少有一个 H1 标题 (# 标题)",
            )

        h1_title = h1_match.group(1).strip()

        return content, h1_title

    def delete_document(self, doc_id: str) -> bool:
        """从所有索引中删除文档.

        Args:
            doc_id: 文档 ID.

        Returns:
            如果删除成功返回 True.
        """
        try:
            # 从向量存储中删除
            self.vector_store.delete_by_doc_id(doc_id)

            # 从 BM25 中删除
            self.bm25_search.delete_by_doc_id(doc_id)
            self.bm25_search.save()

            logger.info(f"[OK] 已删除文档: {doc_id}")
            return True

        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            return False
