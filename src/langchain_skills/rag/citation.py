"""引用追踪和来源映射，用于 RAG 答案."""

import logging
import re
import uuid
from typing import Optional

from .models import Citation, SourceInfo, FusedResult, Answer

logger = logging.getLogger(__name__)


class CitationTracker:
    """追踪引用并映射答案片段到源文档."""

    def __init__(self, citation_format: str = "[{index}]"):
        """初始化引用追踪器.

        Args:
            citation_format: 引用格式字符串，例如 "[{index}]".
        """
        self.citation_format = citation_format

    def add_citations_to_answer(
        self,
        answer_text: str,
        context_results: list[FusedResult],
        max_citations: int = 10,
    ) -> tuple[str, list[Citation], list[SourceInfo]]:
        """为答案添加内联引用.

        Args:
            answer_text: 生成的答案文本.
            context_results: 检索到的上下文结果.
            max_citations: 最大引用数量.

        Returns:
            元组 (带注释的文本, 引用列表, 来源列表).
        """
        if not context_results:
            return answer_text, [], []

        # Ensure answer_text is a string
        if not isinstance(answer_text, str):
            answer_text = str(answer_text)

        # 限制引用数量
        results = context_results[:max_citations]

        # 为每个结果创建来源信息
        sources = []
        for i, result in enumerate(results, start=1):
            source = SourceInfo(
                index=i,
                h1_title=result.h1_title,
                h2_title=result.h2_title,
                excerpt=self._extract_excerpt(result.content),
            )
            sources.append(source)

        # 创建引用
        citations = []
        for i, result in enumerate(results, start=1):
            # 查找结果中是否有任何片段出现在答案中
            segment = self._find_matching_segment(answer_text, result.content)

            if segment:
                citation = Citation(
                    citation_id=str(uuid.uuid4()),
                    answer_segment=segment,
                    chunk_id=result.chunk_id,
                    doc_id=result.doc_id,
                    h1_title=result.h1_title,
                    h2_title=result.h2_title,
                    excerpt=self._extract_excerpt(result.content),
                    source_index=i,
                )
                citations.append(citation)

        return answer_text, citations, sources

    def _extract_excerpt(self, content: str, max_length: int = 150) -> str:
        """从内容中提取短摘录.

        Args:
            content: 完整内容.
            max_length: 最大摘录长度.

        Returns:
            短摘录.
        """
        # 清理 Markdown
        cleaned = re.sub(r"#{1,6}\s+", "", content)
        cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
        # 移除 Markdown 格式标记
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
        cleaned = cleaned.strip()

        if len(cleaned) <= max_length:
            return cleaned

        # 在单词边界处截断
        truncated = cleaned[:max_length]
        last_space = truncated.rfind(" ")
        if last_space > max_length // 2:
            truncated = truncated[:last_space]

        return truncated + "..."

    def _find_matching_segment(
        self,
        answer_text: str,
        source_content: str,
    ) -> Optional[str]:
        """在答案中找到与源对应的匹配片段.

        Args:
            answer_text: 答案文本.
            source_content: 源内容.

        Returns:
            匹配片段或 None.
        """
        # Ensure inputs are strings
        if not isinstance(answer_text, str) or not isinstance(source_content, str):
            return None

        # 简单方法：查找关键短语
        # 将源拆分为句子
        sentences = re.split(r"[.!?]+", source_content)
        sentences = [s.strip() for s in sentences if s.strip()]

        for sentence in sentences:
            # 检查句子中的重要词汇是否出现在答案中
            words = sentence.lower().split()
            significant = [w for w in words if len(w) > 4]

            if len(significant) >= 2:
                matches = sum(1 for w in significant if w in answer_text.lower())
                if matches >= len(significant) * 0.5:
                    return sentence[:100] + "..." if len(sentence) > 100 else sentence

        return None

    def format_answer_with_citations(
        self,
        answer: Answer,
        include_sources: bool = True,
    ) -> str:
        """格式化带引用的答案.

        Args:
            answer: Answer 对象.
            include_sources: 是否包含来源引用.

        Returns:
            格式化的答案字符串.
        """
        output = answer.text

        if include_sources and answer.sources:
            output += "\n\n**来源:**\n"
            for source in answer.sources:
                output += f"[{source.index}] {source.h1_title}"
                if source.h2_title:
                    output += f" > {source.h2_title}"
                output += f"\n  {source.excerpt}\n"

        return output

    def create_answer(
        self,
        text: str,
        citations: list[Citation],
        sources: list[SourceInfo],
    ) -> Answer:
        """创建 Answer 对象.

        Args:
            text: 答案文本.
            citations: 引用列表.
            sources: 来源信息列表.

        Returns:
            Answer 对象.
        """
        return Answer(
            text=text,
            citations=citations,
            sources=sources,
        )
