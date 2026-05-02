"""BM25 全文搜索实现."""

import json
import logging
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from .config import BM25Config
from .exceptions import BM25IndexError
from .models import Chunk

logger = logging.getLogger(__name__)


class BM25Search:
    """BM25 全文搜索索引."""

    def __init__(self, config: Optional[BM25Config] = None):
        """初始化 BM25 搜索.

        Args:
            config: BM25 配置。如未提供则使用默认值.
        """
        self.config = config or BM25Config()
        self._index: Optional[BM25Okapi] = None
        self._chunks: list[Chunk] = []
        self._corpus: list[str] = []
        self._tokenized_corpus: list[list[str]] = []

    def _ensure_index_dir(self) -> Path:
        """确保索引目录存在."""
        path = Path(self.config.index_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _get_index_file(self) -> Path:
        """获取 BM25 索引文件路径."""
        return Path(self.config.index_dir) / "bm25_index.json"

    def _get_chunks_file(self) -> Path:
        """获取块元数据文件路径."""
        return Path(self.config.index_dir) / "chunks_meta.json"

    def build_index(self, chunks: list[Chunk], recreate: bool = False) -> None:
        """从块构建 BM25 索引.

        Args:
            chunks: 要索引的块列表.
            recreate: 如果为 True，从头重建索引.
        """
        if recreate:
            self._index = None
            self._chunks = []
            self._corpus = []

        # 添加新块
        for chunk in chunks:
            if chunk.chunk_id not in [c.chunk_id for c in self._chunks]:
                self._chunks.append(chunk)
                self._corpus.append(chunk.content)

        if not self._corpus:
            self._index = None
            return

        # 分词语料库
        self._tokenized_corpus = [self._tokenize(doc) for doc in self._corpus]

        # 构建索引
        self._index = BM25Okapi(
            self._tokenized_corpus,
            k1=self.config.k1,
            b=self.config.b,
        )
        logger.info(f"已构建包含 {len(self._chunks)} 个文档的 BM25 索引")

    def _tokenize(self, text: str) -> list[str]:
        """简单的空格分词器.

        Args:
            text: 要分词的文本.

        Returns:
            词列表.
        """
        return text.lower().split()

    def add_chunk(self, chunk: Chunk) -> int:
        """将单个块添加到索引.

        Args:
            chunk: 要添加的块.

        Returns:
            BM25 文档 ID.
        """
        # 检查是否已索引
        existing_ids = [c.chunk_id for c in self._chunks]
        if chunk.chunk_id in existing_ids:
            return existing_ids.index(chunk.chunk_id)

        self._chunks.append(chunk)
        self._corpus.append(chunk.content)

        if self._index is None:
            self._tokenized_corpus = [self._tokenize(doc) for doc in self._corpus]
            self._index = BM25Okapi(
                self._tokenized_corpus,
                k1=self.config.k1,
                b=self.config.b,
            )
        else:
            tokenized = self._tokenize(chunk.content)
            self._tokenized_corpus.append(tokenized)
            # 用新文档重建索引
            self._index = BM25Okapi(
                self._tokenized_corpus,
                k1=self.config.k1,
                b=self.config.b,
            )

        bm25_doc_id = len(self._chunks) - 1
        chunk.bm25_doc_id = bm25_doc_id
        return bm25_doc_id

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """搜索匹配的块.

        Args:
            query: 搜索查询.
            top_k: 返回结果数量.
            doc_ids: 可选的文档 ID 过滤器.

        Returns:
            带分数和块信息的搜索结果列表.
        """
        if self._index is None:
            return []

        # 分词查询
        query_tokens = self._tokenize(query)

        # 获取分数
        scores = self._index.get_scores(query_tokens)

        # 获取顶部结果
        doc_scores = list(enumerate(scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (doc_idx, score) in enumerate(doc_scores[:top_k]):
            if doc_idx >= len(self._chunks):
                continue

            chunk = self._chunks[doc_idx]

            # 如果提供了 doc_ids，进行过滤
            if doc_ids and chunk.doc_id not in doc_ids:
                continue

            if score > 0:
                results.append(
                    {
                        "doc_idx": doc_idx,
                        "bm25_doc_id": doc_idx,
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "score": float(score),
                        "rank": rank + 1,
                        "h1_title": chunk.h1_title,
                        "h2_title": chunk.h2_title,
                        "content": chunk.content,
                        "chunk_index": chunk.chunk_index,
                    }
                )

        return results

    def save(self) -> None:
        """将索引保存到磁盘."""
        self._ensure_index_dir()

        index_file = self._get_index_file()
        chunks_file = self._get_chunks_file()

        # 保存索引数据
        if self._index is not None:
            index_data = {
                "k1": self.config.k1,
                "b": self.config.b,
                "doc_len": self._index.doc_len,
                "avgdl": self._index.avgdl,
                "doc_freqs": list(self._index.doc_freqs),
                "corpus_size": self._index.corpus_size,
                "idf": {k: float(v) for k, v in self._index.idf.items()},
            }

            with open(index_file, "w", encoding="utf-8") as f:
                json.dump(index_data, f)

        # 保存块元数据
        chunks_data = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "h1_title": c.h1_title,
                "h2_title": c.h2_title,
                "content": c.content,
                "chunk_index": c.chunk_index,
                "bm25_doc_id": c.bm25_doc_id,
            }
            for c in self._chunks
        ]

        with open(chunks_file, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f)

        logger.info(f"已保存 BM25 索引到 {self.config.index_dir}")

    def load(self) -> bool:
        """从磁盘加载索引.

        Returns:
            如果加载成功返回 True，否则返回 False.
        """
        index_file = self._get_index_file()
        chunks_file = self._get_chunks_file()

        if not index_file.exists() or not chunks_file.exists():
            return False

        try:
            # 加载块
            with open(chunks_file, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)

            self._chunks = [
                Chunk(
                    chunk_id=d["chunk_id"],
                    doc_id=d["doc_id"],
                    h1_title=d.get("h1_title", ""),
                    h2_title=d["h2_title"],
                    chunk_index=d["chunk_index"],
                    content=d["content"],
                    content_length=len(d["content"]),
                    bm25_doc_id=d.get("bm25_doc_id", i),
                )
                for i, d in enumerate(chunks_data)
            ]
            self._corpus = [c.content for c in self._chunks]
            self._tokenized_corpus = [self._tokenize(doc) for doc in self._corpus]

            # 加载索引
            with open(index_file, "r", encoding="utf-8") as f:
                index_data = json.load(f)

            # 重建 BM25 索引
            self._index = BM25Okapi(
                self._tokenized_corpus,
                k1=self.config.k1,
                b=self.config.b,
            )

            logger.info(f"已加载包含 {len(self._chunks)} 个文档的 BM25 索引")
            return True

        except Exception as e:
            logger.error(f"加载 BM25 索引失败: {e}")
            raise BM25IndexError(str(e))

    def delete_by_doc_id(self, doc_id: str) -> None:
        """删除文档的所有块.

        Args:
            doc_id: 文档 ID.
        """
        # 过滤掉块
        new_chunks = [c for c in self._chunks if c.doc_id != doc_id]

        if len(new_chunks) == len(self._chunks):
            return  # 没有变化

        self._chunks = new_chunks
        self._corpus = [c.content for c in self._chunks]
        self._tokenized_corpus = [self._tokenize(doc) for doc in self._corpus]

        if self._corpus:
            self._index = BM25Okapi(
                self._tokenized_corpus,
                k1=self.config.k1,
                b=self.config.b,
            )
        else:
            self._index = None

        logger.info(f"已从 BM25 索引中删除 doc_id: {doc_id} 的块")

    def count(self) -> int:
        """获取已索引文档总数."""
        return len(self._chunks)

    def clear(self) -> None:
        """清空索引."""
        self._index = None
        self._chunks = []
        self._corpus = []
        self._tokenized_corpus = []
