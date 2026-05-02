"""倒数排序融合（RRF）算法实现，用于合并多个检索方法的结果."""

import logging
from .constants import RRF_K
from .models import FusedResult

logger = logging.getLogger(__name__)


class RRFFusion:
    """倒数排序融合算法，用于组合搜索结果.

    RRF 公式: score(d) = sum(1 / (k + rank(d))) 对每个检索方法求和
    """

    def __init__(self, k: int = RRF_K):
        """初始化 RRF 融合器.

        Args:
            k: RRF 常数，默认值为 60.
        """
        self.k = k

    def fuse(
        self,
        vector_results: list[dict],
        bm25_results: list[dict],
        top_k: int = 10,
    ) -> list[FusedResult]:
        """融合向量搜索和 BM25 搜索的结果.

        Args:
            vector_results: 向量搜索结果.
            bm25_results: BM25 搜索结果.
            top_k: 返回的最终结果数量.

        Returns:
            按融合分数排序的 FusedResult 列表.
        """
        if not vector_results and not bm25_results:
            return []

        # 分数映射: chunk_id -> RRF 分数
        scores: dict[str, dict] = {}

        # 添加向量分数
        for rank, result in enumerate(vector_results, start=1):
            chunk_id = result.get("chunk_id") or result.get("payload", {}).get("chunk_id")
            if not chunk_id:
                continue

            payload = result.get("payload", {})
            if chunk_id not in scores:
                scores[chunk_id] = {
                    "chunk_id": chunk_id,
                    "doc_id": payload.get("doc_id", ""),
                    "h1_title": payload.get("h1_title", ""),
                    "h2_title": payload.get("h2_title", ""),
                    "content": payload.get("content", ""),
                    "vector_score": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                }

            rrf_contribution = 1.0 / (self.k + rank)
            scores[chunk_id]["rrf_score"] += rrf_contribution
            scores[chunk_id]["vector_score"] = result.get("score", 0.0)
            scores[chunk_id]["vector_rank"] = rank

        # 添加 BM25 分数
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result.get("chunk_id") or result.get("payload", {}).get("chunk_id")
            if not chunk_id:
                continue

            payload = result.get("payload", {})
            if chunk_id not in scores:
                scores[chunk_id] = {
                    "chunk_id": chunk_id,
                    "doc_id": payload.get("doc_id", result.get("doc_id", "")),
                    "h1_title": payload.get("h1_title", result.get("h1_title", "")),
                    "h2_title": result.get("h2_title", payload.get("h2_title", "")),
                    "content": payload.get("content", result.get("content", "")),
                    "vector_score": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                }

            rrf_contribution = 1.0 / (self.k + rank)
            scores[chunk_id]["rrf_score"] += rrf_contribution
            scores[chunk_id]["bm25_score"] = result.get("score", 0.0)
            scores[chunk_id]["bm25_rank"] = rank

        # 转换为 FusedResult 并排序
        fused = []
        for chunk_id, data in scores.items():
            fused.append(
                FusedResult(
                    chunk_id=chunk_id,
                    doc_id=data["doc_id"],
                    h1_title=data["h1_title"],
                    h2_title=data["h2_title"],
                    content=data["content"],
                    fused_score=data["rrf_score"],
                    vector_score=data["vector_score"],
                    bm25_score=data["bm25_score"],
                    vector_rank=data["vector_rank"],
                    bm25_rank=data["bm25_rank"],
                )
            )

        # 按融合分数降序排序
        fused.sort(key=lambda x: x.fused_score, reverse=True)

        # 分配最终排名
        for i, result in enumerate(fused[:top_k], start=1):
            result.rank = i

        return fused[:top_k]

    def fuse_multiple(
        self,
        result_sets: list[list[dict]],
        top_k: int = 10,
    ) -> list[dict]:
        """融合多个检索方法的结果.

        Args:
            result_sets: 不同方法的结果集列表.
            top_k: 返回的最终结果数量.

        Returns:
            按融合分数排序的结果列表.
        """
        if not result_sets:
            return []

        scores: dict[str, dict] = {}

        for result_set in result_sets:
            for rank, result in enumerate(result_set, start=1):
                chunk_id = result.get("chunk_id") or result.get("payload", {}).get("chunk_id")
                if not chunk_id:
                    continue

                if chunk_id not in scores:
                    scores[chunk_id] = {
                        "chunk_id": chunk_id,
                        "data": result,
                        "rrf_score": 0.0,
                        "method_scores": {},
                    }

                rrf_contribution = 1.0 / (self.k + rank)
                scores[chunk_id]["rrf_score"] += rrf_contribution

        # 按融合分数排序
        sorted_scores = sorted(
            scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        return [
            {
                **result["data"],
                "fused_score": result["rrf_score"],
            }
            for result in sorted_scores[:top_k]
        ]
