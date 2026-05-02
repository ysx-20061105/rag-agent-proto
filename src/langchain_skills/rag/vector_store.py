"""Qdrant HNSW 向量存储实现."""

import logging
from typing import Optional

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchAny,
)

from .config import QdrantConfig, EmbeddingConfig
from .exceptions import QdrantConnectionError, EmbeddingError
from .models import Chunk, FusedResult

logger = logging.getLogger(__name__)


class QdrantHNSWStore:
    """带有 HNSW 索引的 Qdrant 向量存储."""

    def __init__(
        self,
        config: Optional[QdrantConfig] = None,
        embedding_config: Optional[EmbeddingConfig] = None,
    ):
        """初始化 Qdrant 存储.

        Args:
            config: Qdrant 配置。如未提供则使用默认值.
            embedding_config: 嵌入模型配置。如未提供则使用默认值.
        """
        self.config = config or QdrantConfig()
        self.embedding_config = embedding_config or EmbeddingConfig()
        self._client: Optional[QdrantClient] = None

    def _get_client(self) -> QdrantClient:
        """获取或创建 Qdrant 客户端."""
        if self._client is None:
            try:
                self._client = QdrantClient(
                    url=self.config.url,
                    timeout=self.config.timeout,
                )
            except Exception as e:
                raise QdrantConnectionError(str(e))
        return self._client

    def initialize(
        self,
        recreate: bool = False,
    ) -> None:
        """初始化 Qdrant 集合.

        Args:
            recreate: 如果为 True，删除并重新创建集合.
        """
        client = self._get_client()

        # 设置距离度量
        distance = (
            Distance.COSINE
            if self.config.distance == "Cosine"
            else Distance.DOT
        )

        if recreate:
            try:
                client.delete_collection(self.config.collection)
                logger.info(f"已删除集合: {self.config.collection}")
            except Exception:
                pass

        try:
            client.create_collection(
                collection_name=self.config.collection,
                vectors_config=VectorParams(
                    size=self.config.vector_size,
                    distance=distance,
                ),
            )
            logger.info(f"已创建集合: {self.config.collection}")
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise QdrantConnectionError(f"创建集合失败: {e}")

    def _ollama_embed(self, texts: list[str]) -> list[list[float]]:
        """通过 Ollama API 生成嵌入向量."""
        embeddings = []
        for text in texts:
            response = requests.post(
                f"{self.embedding_config.ollama_host}/api/embeddings",
                json={"model": self.embedding_config.model_name, "prompt": text},
                timeout=60,
            )
            response.raise_for_status()
            embeddings.append(response.json()["embedding"])
        return embeddings

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """为文本生成嵌入向量.

        Args:
            texts: 文本字符串列表.

        Returns:
            嵌入向量列表.
        """
        try:
            if self.embedding_config.provider == "ollama":
                return self._ollama_embed(texts)
            else:
                from sentence_transformers import SentenceTransformer
                embedder = SentenceTransformer(
                    self.embedding_config.model_name,
                    device=self.embedding_config.device,
                )
                embeddings = embedder.encode(
                    texts,
                    batch_size=self.embedding_config.batch_size,
                    normalize_embeddings=self.embedding_config.normalize,
                    show_progress_bar=False,
                )
                return embeddings.tolist()
        except Exception as e:
            raise EmbeddingError(str(e))

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> list[str]:
        """将块添加到向量存储.

        Args:
            chunks: 要添加的块列表.
            embeddings: 对应的嵌入向量.

        Returns:
            向量 ID 列表.
        """
        client = self._get_client()
        vector_ids = []

        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # 使用整数索引作为 ID（Qdrant 可能配置为 uint64）
            vector_id = i + 1
            vector_ids.append(str(vector_id))

            point = PointStruct(
                id=vector_id,
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "h1_title": chunk.h1_title,
                    "h2_title": chunk.h2_title,
                    "content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                },
            )
            points.append(point)

        client.upsert(
            collection_name=self.config.collection,
            points=points,
        )
        logger.info(f"已添加 {len(points)} 个块到集合")

        return vector_ids

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """搜索相似的块.

        Args:
            query: 搜索查询.
            top_k: 返回结果数量.
            doc_ids: 可选的文档 ID 过滤器.

        Returns:
            带有分数和载荷的搜索结果列表.
        """
        client = self._get_client()
        query_embedding = self.embed_texts([query])[0]

        # 如果提供了 doc_ids，构建过滤器
        search_filter = None
        if doc_ids:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchAny(any=doc_ids),
                    )
                ]
            )

        try:
            response = client.query_points(
                collection_name=self.config.collection,
                query=query_embedding,
                limit=top_k,
                query_filter=search_filter,
                with_payload=True,
            )

            return [
                {
                    "id": hit.id,
                    "score": hit.score,
                    "payload": hit.payload,
                }
                for hit in response.points
            ]
        except Exception as e:
            raise QdrantConnectionError(str(e))

    def get_chunk(self, vector_id: str) -> Optional[dict]:
        """通过向量 ID 获取块.

        Args:
            vector_id: 向量 ID.

        Returns:
            块数据或 None（如果未找到）.
        """
        client = self._get_client()
        try:
            results = client.retrieve(
                collection_name=self.config.collection,
                ids=[int(vector_id)],
                with_payload=True,
            )
            if results:
                return {
                    "id": results[0].id,
                    "payload": results[0].payload,
                }
            return None
        except Exception:
            return None

    def delete_by_doc_id(self, doc_id: str) -> None:
        """删除文档的所有块.

        Args:
            doc_id: 文档 ID.
        """
        client = self._get_client()
        try:
            client.delete(
                collection_name=self.config.collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="doc_id",
                            match=MatchAny(any=[doc_id]),
                        )
                    ]
                ),
            )
            logger.info(f"已删除 doc_id: {doc_id} 的块")
        except Exception as e:
            logger.error(f"删除块失败: {e}")

    def count(self) -> int:
        """获取向量总数."""
        client = self._get_client()
        try:
            info = client.get_collection(self.config.collection)
            return info.vectors_count
        except Exception:
            return 0

    def close(self) -> None:
        """关闭客户端连接."""
        if self._client:
            self._client.close()
            self._client = None


if __name__ == '__main__':
    config=QdrantConfig(
        host="192.168.237.134", port=6333, collection="hybrid_rag_chunks"
    )
    qdrant=QdrantHNSWStore(config=config)
    qdrant.initialize()