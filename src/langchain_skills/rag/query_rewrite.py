"""查询改写模块，用于生成多个查询变体."""

import logging
import os
import uuid
from typing import Optional

from .config import get_config
from .models import Query

logger = logging.getLogger(__name__)


def _get_llm_config(model_name: Optional[str] = None):
    """获取 LLM 配置（从环境变量或默认）."""
    config = {
        "model": model_name or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250514"),
        "model_provider": "anthropic",
        "temperature": 1.0,
        "max_tokens": 500,
    }
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    if api_key:
        config["api_key"] = api_key
    if base_url:
        config["base_url"] = base_url
    return config


class QueryRewrite:
    """使用 LLM 生成多个查询变体."""

    def __init__(
        self,
        num_variants: int = 3,
        model_name: Optional[str] = None,
    ):
        """初始化查询改写.

        Args:
            num_variants: 要生成的查询变体数量.
            model_name: 模型名称.
        """
        config = get_config()
        self.num_variants = num_variants or config.search.num_query_variants
        self.model_name = model_name or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250514")

    async def rewrite_async(
        self,
        query: str,
    ) -> list[str]:
        """使用 LLM 异步改写查询.

        Args:
            query: 原始查询.

        Returns:
            包含原始查询在内的改写查询列表.
        """
        from langchain.chat_models import init_chat_model

        llm_config = _get_llm_config(self.model_name)
        model_name = llm_config.pop("model")

        try:
            llm = init_chat_model(model_name, **llm_config)
        except Exception as e:
            logger.error(f"LLM 初始化失败: {e}")
            return [query]

        prompt = self._build_rewrite_prompt(query)

        try:
            response = await llm.ainvoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            variants = self._parse_variants(text)
            return variants if variants else [query]
        except Exception as e:
            logger.error(f"查询改写失败: {e}")
            return [query]

    def rewrite(self, query: str) -> list[str]:
        """同步改写查询.

        Args:
            query: 原始查询.

        Returns:
            包含原始查询在内的改写查询列表.
        """
        from langchain.chat_models import init_chat_model

        llm_config = _get_llm_config(self.model_name)
        model_name = llm_config.pop("model")

        try:
            llm = init_chat_model(model_name, **llm_config)
        except Exception as e:
            logger.error(f"LLM 初始化失败: {e}")
            return [query]

        prompt = self._build_rewrite_prompt(query)

        try:
            response = llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            variants = self._parse_variants(text)
            return variants if variants else [query]
        except Exception as e:
            logger.error(f"查询改写失败: {e}")
            return [query]

    def _build_rewrite_prompt(self, query: str) -> str:
        """构建查询改写的提示词."""
        return f"""给定以下用户查询，生成 {self.num_variants} 个可选查询变体，
以帮助在知识库中找到相关文档。

原始查询: "{query}"

生成 {self.num_variants} 个变体，要求：
1. 使用不同的同义词
2. 扩大或缩小范围
3. 从不同角度重新表述
4. 如适用，包含技术术语

请以简单的编号列表格式回复，每行一个变体。
只输出变体，不要解释。

变体:"""

    def _parse_variants(self, text: str) -> list[str]:
        """从 LLM 响应中解析查询变体."""
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text)

        lines = text.strip().split("\n")
        variants = []

        for line in lines:
            cleaned = line.strip()
            cleaned = cleaned.lstrip("0123456789.-) ")
            cleaned = cleaned.strip('"')

            if cleaned and len(cleaned) > 2:
                variants.append(cleaned)

            if len(variants) >= self.num_variants:
                break

        return variants[: self.num_variants]

    def create_query_record(self, query: str, rewritten: list[str]) -> Query:
        """创建查询记录."""
        return Query(
            query_id=str(uuid.uuid4()),
            original_text=query,
            rewritten_queries=rewritten,
        )