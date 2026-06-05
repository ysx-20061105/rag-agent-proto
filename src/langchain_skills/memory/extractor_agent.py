"""记忆提取Agent模块.

基于 LLM 的记忆提取 Agent，从对话历史中提取结构化记忆。
运行时静默，不在 CLI 输出任何内容。
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

from .config import ExtractionAgentConfig, get_config
from .models import Memory, MemoryType, Message

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """提取结果."""

    summary: str = ""
    preferences: List[str] = None
    facts: List[str] = None
    important_code: List[str] = None

    def __post_init__(self):
        if self.preferences is None:
            self.preferences = []
        if self.facts is None:
            self.facts = []
        if self.important_code is None:
            self.important_code = []


EXTRACTION_PROMPT = """分析以下对话，提取关键信息。返回 JSON 格式：

{{
  "summary": "对话摘要（100字以内）",
  "preferences": ["用户偏好1", "用户偏好2"],
  "facts": ["事实1", "事实2"],
  "important_code": ["关键代码片段或决策"]
}}

对话内容：
{conversation}

只返回 JSON，不要其他内容。"""


class MemoryExtractorAgent:
    """基于 LLM 的记忆提取 Agent.

    从对话历史中提取摘要、偏好、事实，存储到长期记忆。
    运行时静默，不在 CLI 输出任何内容。
    """

    def __init__(self, config: Optional[ExtractionAgentConfig] = None):
        """初始化记忆提取 Agent.

        Args:
            config: 提取Agent配置，如未提供则使用全局配置
        """
        self.config = config or get_config().extraction_agent
        self._llm = None

    def _init_llm(self):
        """初始化 LLM（延迟加载）."""
        if self._llm is not None:
            return self._llm

        try:
            from langchain.chat_models import init_chat_model

            api_key = self.config.api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
            base_url = self.config.base_url or os.getenv("ANTHROPIC_BASE_URL")

            init_kwargs = {
                "temperature": 0.0,
                "max_tokens": self.config.max_extract_tokens,
            }

            if api_key:
                init_kwargs["api_key"] = api_key
            if base_url:
                init_kwargs["base_url"] = base_url

            self._llm = init_chat_model(
                model_provider="anthropic",
                model=self.config.model,
                **init_kwargs,
            )
            return self._llm

        except Exception as e:
            logger.warning(f"初始化提取Agent LLM失败: {e}")
            return None

    def _format_conversation(self, messages: List[Message]) -> str:
        """将消息列表格式化为对话文本.

        Args:
            messages: 消息列表

        Returns:
            格式化的对话文本
        """
        parts = []
        for msg in messages:
            if msg.role == "user":
                parts.append(f"用户: {msg.content[:200]}")
            elif msg.role == "assistant":
                parts.append(f"助手: {msg.content[:200]}")
            elif msg.role == "tool_call":
                parts.append(f"[工具调用] {msg.tool_name}: {msg.content[:100]}")
            elif msg.role == "tool_result":
                parts.append(f"[工具结果] {msg.tool_name}: {msg.content[:200]}")
        return "\n".join(parts)

    def _call_llm(self, conversation: str) -> Optional[ExtractionResult]:
        """调用 LLM 提取记忆.

        Args:
            conversation: 格式化的对话文本

        Returns:
            提取结果，失败时返回 None
        """
        llm = self._init_llm()
        if llm is None:
            return None

        try:
            prompt = EXTRACTION_PROMPT.format(conversation=conversation)
            response = llm.invoke(prompt)

            # 解析响应
            content = response.content if hasattr(response, "content") else str(response)
            # 尝试提取 JSON
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            data = json.loads(content.strip())
            return ExtractionResult(
                summary=data.get("summary", ""),
                preferences=data.get("preferences", []),
                facts=data.get("facts", []),
                important_code=data.get("important_code", []),
            )
        except Exception as e:
            logger.warning(f"提取Agent调用LLM失败: {e}")
            return None

    def _to_memories(
        self, result: ExtractionResult, session_id: str
    ) -> List[Memory]:
        """将提取结果转换为 Memory 对象.

        Args:
            result: 提取结果
            session_id: 会话ID

        Returns:
            Memory 对象列表
        """
        memories = []

        if result.summary:
            memories.append(Memory(
                session_id=session_id,
                memory_type=MemoryType.SUMMARY,
                content=result.summary,
                importance_score=0.7,
            ))

        for pref in result.preferences:
            if pref:
                memories.append(Memory(
                    session_id=session_id,
                    memory_type=MemoryType.PREFERENCE,
                    content=pref,
                    importance_score=0.6,
                ))

        for fact in result.facts:
            if fact:
                memories.append(Memory(
                    session_id=session_id,
                    memory_type=MemoryType.FACT,
                    content=fact,
                    importance_score=0.7,
                ))

        for code in result.important_code:
            if code:
                memories.append(Memory(
                    session_id=session_id,
                    memory_type=MemoryType.CONVERSATION,
                    content=code,
                    importance_score=0.8,
                ))

        return memories

    def extract(
        self, messages: List[Message], session_id: str = ""
    ) -> List[Memory]:
        """从消息列表中提取记忆.

        Args:
            messages: 消息列表
            session_id: 会话ID

        Returns:
            提取的 Memory 对象列表
        """
        if not self.config.enabled:
            return []

        if not messages:
            return []

        conversation = self._format_conversation(messages)
        result = self._call_llm(conversation)

        if result is None:
            return []

        return self._to_memories(result, session_id)

    def extract_summary(self, messages: List[Message]) -> str:
        """仅提取摘要（不存储到长期记忆）.

        Args:
            messages: 消息列表

        Returns:
            摘要文本
        """
        if not self.config.enabled or not messages:
            return ""

        conversation = self._format_conversation(messages)
        result = self._call_llm(conversation)

        if result is None:
            return ""

        return result.summary
