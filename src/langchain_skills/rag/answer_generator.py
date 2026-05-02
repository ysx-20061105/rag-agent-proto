"""使用 LLM 生成带引用的答案."""

import logging
import os
from typing import Optional

from .citation import CitationTracker
from .models import FusedResult, Answer

logger = logging.getLogger(__name__)


def _get_llm_config(model_name: Optional[str] = None):
    """获取 LLM 配置（从环境变量或默认）."""
    config = {
        "model": model_name or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250514"),
        "model_provider": "anthropic",
        "temperature": 1.0,
        "max_tokens": 1000,
    }
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    if api_key:
        config["api_key"] = api_key
    if base_url:
        config["base_url"] = base_url
    return config


class AnswerGenerator:
    """从检索到的上下文中生成带引用的答案."""

    def __init__(
        self,
        citation_tracker: Optional[CitationTracker] = None,
        model_name: Optional[str] = None,
    ):
        """初始化答案生成器.

        Args:
            citation_tracker: 引用追踪器实例.
            model_name: 模型名称.
        """
        self.citation_tracker = citation_tracker or CitationTracker()
        self.model_name = model_name or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5-20250514")

    async def generate_async(
        self,
        query: str,
        context_results: list[FusedResult],
        include_citations: bool = True,
    ) -> Answer:
        """异步生成答案.

        Args:
            query: 用户查询.
            context_results: 检索到的上下文.
            include_citations: 是否包含引用.

        Returns:
            Answer 对象.
        """
        from langchain.chat_models import init_chat_model

        llm_config = _get_llm_config(self.model_name)
        model_name = llm_config.pop("model")

        try:
            llm = init_chat_model(model_name, **llm_config)
        except Exception as e:
            logger.error(f"LLM 初始化失败: {e}")
            return self._simple_answer(query, context_results)

        context_str = self._build_context(context_results)
        prompt = self._build_generation_prompt(query, context_str)

        try:
            response = await llm.ainvoke(prompt)
            answer_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error(f"答案生成失败: {e}")
            return self._simple_answer(query, context_results)

        if include_citations:
            answer_text, citations, sources = self.citation_tracker.add_citations_to_answer(
                answer_text,
                context_results,
            )
        else:
            citations = []
            sources = []

        return Answer(
            text=answer_text,
            citations=citations,
            sources=sources,
        )

    def generate(
        self,
        query: str,
        context_results: list[FusedResult],
        include_citations: bool = True,
    ) -> Answer:
        """同步生成答案.

        Args:
            query: 用户查询.
            context_results: 检索到的上下文.
            include_citations: 是否包含引用.

        Returns:
            Answer 对象.
        """
        from langchain.chat_models import init_chat_model

        llm_config = _get_llm_config(self.model_name)
        model_name = llm_config.pop("model")

        try:
            llm = init_chat_model(model_name, **llm_config)
        except Exception as e:
            logger.error(f"LLM 初始化失败: {e}")
            return self._simple_answer(query, context_results)

        context_str = self._build_context(context_results)
        prompt = self._build_generation_prompt(query, context_str)

        try:
            response = llm.invoke(prompt)
            answer_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error(f"答案生成失败: {e}")
            return self._simple_answer(query, context_results)

        if include_citations:
            answer_text, citations, sources = self.citation_tracker.add_citations_to_answer(
                answer_text,
                context_results,
            )
        else:
            citations = []
            sources = []

        return Answer(
            text=answer_text,
            citations=citations,
            sources=sources,
        )

    def _build_context(self, results: list[FusedResult]) -> str:
        """从结果构建上下文字符串."""
        context_parts = []
        for i, result in enumerate(results, start=1):
            part = f"[{i}] {result.h2_title}\n{result.content[:500]}"
            context_parts.append(part)
        return "\n\n---\n\n".join(context_parts)

    def _build_generation_prompt(
        self,
        query: str,
        context: str,
    ) -> str:
        """构建答案生成的提示词."""
        return f"""基于以下上下文，回答用户的问题。
如果上下文中没有相关信息，请说明。

问题: {query}

上下文:
{context}

请提供清晰、简洁的回答。使用内联引用如 [1]、[2] 来引用来源。
"""

    def _simple_answer(
        self,
        query: str,
        context_results: list[FusedResult],
    ) -> Answer:
        """不使用 LLM 生成简单答案."""
        if not context_results:
            return Answer(
                text="未找到相关上下文。",
                citations=[],
                sources=[],
            )

        top_result = context_results[0]
        answer_text = f"基于检索到的上下文:\n\n{top_result.content[:300]}"
        if len(top_result.content) > 300:
            answer_text += "..."

        return Answer(
            text=answer_text,
            citations=[],
            sources=[],
        )