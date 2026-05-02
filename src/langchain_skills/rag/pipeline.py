"""Hybrid RAG Pipeline - 编排所有 RAG 组件."""

import logging
from typing import Optional

from .bm25_search import BM25Search
from .citation import CitationTracker
from .config import RAGConfig, get_config
from .fusion import RRFFusion
from .models import FusedResult, UploadResult, Answer
from .query_rewrite import QueryRewrite
from .uploader import DocumentUploader
from .vector_store import QdrantHNSWStore
from .answer_generator import AnswerGenerator

logger = logging.getLogger(__name__)


class HybridRAGPipeline:
    """整合所有组件的完整 RAG Pipeline."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        initialize: bool = False,
    ):
        """初始化 Hybrid RAG Pipeline.

        Args:
            config: RAG 配置.
            initialize: 是否在创建时初始化存储.
        """
        # self.config = config or get_config()
        self.config = get_config()

        # 初始化组件
        self.vector_store = QdrantHNSWStore(self.config.qdrant)
        self.bm25_search = BM25Search(self.config.bm25)
        self.fusion = RRFFusion(k=self.config.search.rrf_k)
        self.uploader = DocumentUploader(
            vector_store=self.vector_store,
            bm25_search=self.bm25_search,
        )
        self.query_rewrite = QueryRewrite(
            num_variants=self.config.search.num_query_variants,
        )
        self.citation_tracker = CitationTracker()
        self.answer_generator = AnswerGenerator(
            citation_tracker=self.citation_tracker,
        )

        # 如果存在则加载 BM25 索引
        if not self.bm25_search.load():
            logger.info("未找到现有 BM25 索引")

        # 如果请求则初始化向量存储
        if initialize:
            self.initialize()

    def initialize(self, recreate: bool = False) -> None:
        """初始化存储系统.

        Args:
            recreate: 是否重新创建集合.
        """
        try:
            self.vector_store.initialize(recreate=recreate)
            logger.info("向量存储已初始化")
        except Exception as e:
            logger.warning(f"向量存储初始化失败: {e}")

    def upload(self, file_path: str) -> UploadResult:
        """上传并索引文档.

        Args:
            file_path: 文档路径.

        Returns:
            上传结果.
        """
        logger.info(f"上传文档: {file_path}")
        return self.uploader.upload_document(file_path)

    def upload_batch(self, file_paths: list[str]) -> list[UploadResult]:
        """批量上传文档.

        Args:
            file_paths: 文件路径列表.

        Returns:
            上传结果列表.
        """
        results = []
        for path in file_paths:
            result = self.upload(path)
            results.append(result)
        return results

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_rewrite: bool = True,
    ) -> list[FusedResult]:
        """执行混合搜索.

        Args:
            query: 搜索查询.
            top_k: 结果数量.
            use_rewrite: 是否使用查询改写.

        Returns:
            FusedResult 列表.
        """
        top_k = top_k or self.config.search.top_k
        vector_top_k = self.config.search.vector_top_k
        bm25_top_k = self.config.search.bm25_top_k

        # 查询改写
        if use_rewrite:
            rewritten_queries = self.query_rewrite.rewrite(query)
        else:
            rewritten_queries = [query]

        logger.info(f"使用 {len(rewritten_queries)} 个查询变体进行搜索")

        # 从所有查询收集结果
        all_vector_results = []
        all_bm25_results = []

        for q in rewritten_queries:
            # 向量搜索
            try:
                vector_results = self.vector_store.search(
                    q,
                    top_k=vector_top_k,
                )
                all_vector_results.extend(vector_results)
            except Exception as e:
                logger.warning(f"向量搜索失败: {e}")

            # BM25 搜索
            try:
                bm25_results = self.bm25_search.search(
                    q,
                    top_k=bm25_top_k,
                )
                all_bm25_results.extend(bm25_results)
            except Exception as e:
                logger.warning(f"BM25 搜索失败: {e}")

        # 去重并合并结果
        vector_results = self._deduplicate_results(all_vector_results)
        bm25_results = self._deduplicate_results(all_bm25_results)

        # 融合结果
        fused = self.fusion.fuse(
            vector_results,
            bm25_results,
            top_k=top_k,
        )

        return fused

    def _deduplicate_results(self, results: list[dict]) -> list[dict]:
        """对搜索结果去重.

        Args:
            results: 原始结果.

        Returns:
            按分数排序的去重结果.
        """
        seen = {}
        for result in results:
            # chunk_id 可能在顶层（BM25）或 payload 内部（向量搜索）
            chunk_id = result.get("chunk_id") or result.get("payload", {}).get("chunk_id")
            if chunk_id and chunk_id not in seen:
                seen[chunk_id] = result
            elif chunk_id in seen:
                # 保留较高分数
                if result.get("score", 0) > seen[chunk_id].get("score", 0):
                    seen[chunk_id] = result

        deduped = list(seen.values())
        deduped.sort(key=lambda x: x.get("score", 0), reverse=True)
        return deduped

    def search_and_answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_citations: bool = True,
    ) -> Answer:
        """搜索并生成答案.

        Args:
            query: 搜索查询.
            top_k: 结果数量.
            include_citations: 是否包含引用.

        Returns:
            Answer 对象.
        """
        # 搜索
        results = self.search(query, top_k=top_k)

        if not results:
            return Answer(
                text="未找到相关结果。",
                citations=[],
                sources=[],
            )

        # 生成答案
        return self.answer_generator.generate(
            query,
            results,
            include_citations=include_citations,
        )

    async def search_and_answer_async(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_citations: bool = True,
    ) -> Answer:
        """异步搜索并生成答案.

        Args:
            query: 搜索查询.
            top_k: 结果数量.
            include_citations: 是否包含引用.

        Returns:
            Answer 对象.
        """
        # 搜索
        results = self.search(query, top_k=top_k)

        if not results:
            return Answer(
                text="未找到相关结果。",
                citations=[],
                sources=[],
            )

        # 生成答案
        return await self.answer_generator.generate_async(
            query,
            results,
            include_citations=include_citations,
        )

    def delete_document(self, doc_id: str) -> bool:
        """从所有索引中删除文档.

        Args:
            doc_id: 文档 ID.

        Returns:
            如果成功返回 True.
        """
        return self.uploader.delete_document(doc_id)

    def get_stats(self) -> dict:
        """获取 Pipeline 统计信息.

        Returns:
            统计信息字典.
        """
        return {
            "vector_count": self.vector_store.count(),
            "bm25_count": self.bm25_search.count(),
            "qdrant_url": self.config.qdrant.url,
            "collection": self.config.qdrant.collection,
        }

    def close(self) -> None:
        """关闭连接."""
        self.vector_store.close()
        self.bm25_search.save()