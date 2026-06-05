"""上下文管理器模块.

统一管理提示词、记忆、工具，动态构建上下文。
"""

import logging
from typing import Any, Dict, List, Optional

from ..memory.memory_manager import MemoryManager
from ..memory.models import Memory, MemoryType
from ..logger import get_context_logger
from .prompt import PromptBuilder
from .types import BuildContext, ContextConfig, ContextMetadata

logger = logging.getLogger(__name__)


class ContextManager:
    """上下文管理器.

    统一管理：
    - 系统提示词（动态构建，包含记忆摘要）
    - 记忆（短期 + 长期，注入到消息列表）
    - 工具上下文（通过 SkillAgentContext 传递）
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager],
        skill_loader=None,
        config: Optional[ContextConfig] = None,
    ):
        """初始化上下文管理器.

        Args:
            memory_manager: 记忆管理器实例
            skill_loader: Skill 加载器实例
            config: 上下文配置
        """
        self.memory_manager = memory_manager
        self.skill_loader = skill_loader
        self.config = config or ContextConfig()
        self.prompt_builder = PromptBuilder(skill_loader)
        self.context_logger = get_context_logger()

    def build_context(
        self,
        session_id: str,
        user_message: str,
        rag_mode: bool = False,
    ) -> BuildContext:
        """构建完整上下文.

        流程：
        1. 从 ShortTermMemory 获取对话历史
        2. 构建动态系统提示词（包含记忆摘要）
        3. 获取相关长期记忆
        4. 将记忆注入到消息列表
        5. 转换消息格式（dict → LangChain Message）
        6. 返回完整上下文

        Args:
            session_id: 会话ID
            user_message: 用户消息
            rag_mode: 是否使用 RAG 模式

        Returns:
            构建的上下文
        """
        logger.debug(f"构建上下文: session={session_id}, rag_mode={rag_mode}")

        # 1. 从短期记忆获取对话历史（最近20条）
        history_messages = self._get_history_from_short_term(session_id)

        # 2. 构建动态系统提示词
        memory_summary = self._get_memory_summary(session_id)
        system_prompt = self.prompt_builder.build(
            memory_summary=memory_summary,
            rag_mode=rag_mode,
        )
        logger.debug(f"系统提示词长度: {len(system_prompt)}")

        # 3. 获取相关长期记忆
        memory_context = self._get_memory_context(session_id, user_message)

        # 4. 构建完整消息列表（历史 + 当前消息）
        base_messages = history_messages + [{"role": "user", "content": user_message}]
        messages = self._inject_memory(base_messages, memory_context)

        # 5. 转换为 LangChain Message 格式
        langchain_messages = self._convert_to_langchain_messages(messages)

        # 6. 构建元数据
        metadata = self._build_metadata(session_id, memory_context)

        # 记录上下文构建日志
        self.context_logger.log_context_build(
            session_id=session_id,
            user_message=user_message,
            memory_count=metadata.memory_count,
            has_memory_context=metadata.has_memory_context,
        )

        return BuildContext(
            system_prompt=system_prompt,
            memory_context=memory_context,
            messages=langchain_messages,
            metadata=metadata,
        )

    def _get_history_from_short_term(self, session_id: str) -> List[Dict[str, Any]]:
        """从短期记忆获取对话历史.

        将 tool_call/tool_result 消息转换为可读格式，
        保持 user/assistant/system 消息不变。

        Args:
            session_id: 会话ID

        Returns:
            历史消息列表
        """
        if not self.memory_manager:
            return []

        messages = self.memory_manager.short_term.get_messages(session_id)
        result = []

        for msg in messages:
            if msg.role in ("user", "assistant", "system"):
                result.append({"role": msg.role, "content": msg.content})
            elif msg.role == "tool_call":
                # 工具调用转换为 assistant 消息的一部分
                tool_summary = f"[调用工具 {msg.tool_name}] {msg.content[:100]}"
                if result and result[-1]["role"] == "assistant":
                    result[-1]["content"] += f"\n{tool_summary}"
                else:
                    result.append({"role": "assistant", "content": tool_summary})
            elif msg.role == "tool_result":
                # 工具结果转换为 system 消息
                tool_summary = f"[工具结果 {msg.tool_name}] {msg.content[:200]}"
                result.append({"role": "system", "content": tool_summary})

        return result

    def _convert_to_langchain_messages(
        self, messages: List[Dict[str, Any]]
    ) -> List:
        """将 dict 消息转换为 LangChain Message 格式.

        Args:
            messages: dict 格式的消息列表

        Returns:
            LangChain Message 列表
        """
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

        langchain_messages = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")

            if role == "user":
                langchain_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                langchain_messages.append(AIMessage(content=content))
            elif role == "system":
                langchain_messages.append(SystemMessage(content=content))

        return langchain_messages

    def _get_memory_summary(self, session_id: str) -> str:
        """获取记忆摘要（用于系统提示词）.

        包含用户偏好和重要事实。

        Args:
            session_id: 会话ID

        Returns:
            记忆摘要字符串
        """
        if not self.memory_manager:
            return ""

        parts = []

        # 获取用户偏好
        preferences = self.memory_manager.long_term.search_memories(
            "", memory_type=MemoryType.PREFERENCE, limit=5
        )
        if preferences:
            pref_texts = [p.content[:80] for p in preferences]
            parts.append("用户偏好：" + "；".join(pref_texts))

        # 获取重要事实
        facts = self.memory_manager.long_term.search_memories(
            "", memory_type=MemoryType.FACT, limit=5
        )
        if facts:
            fact_texts = [f.content[:80] for f in facts]
            parts.append("已知事实：" + "；".join(fact_texts))

        return "\n".join(parts)

    def _get_memory_context(self, session_id: str, user_message: str) -> str:
        """获取记忆上下文（用于消息注入）.

        搜索与当前消息相关的长期记忆。

        Args:
            session_id: 会话ID
            user_message: 用户消息

        Returns:
            记忆上下文字符串
        """
        if not self.memory_manager or not self.config.enable_memory_injection:
            return ""

        # 搜索相关长期记忆
        memories = self.memory_manager.search_relevant_memories(user_message, limit=3)
        
        # 如果没有找到相关记忆，获取最近的事实和偏好记忆
        if not memories:
            memories = []
            # 获取用户偏好
            preferences = self.memory_manager.long_term.search_memories(
                "", memory_type=MemoryType.PREFERENCE, limit=2
            )
            memories.extend(preferences)
            # 获取重要事实
            facts = self.memory_manager.long_term.search_memories(
                "", memory_type=MemoryType.FACT, limit=2
            )
            memories.extend(facts)

        if not memories:
            return ""

        # 计算 token 估算
        parts = ["<memory_context>"]
        current_tokens = 0
        max_tokens = self.config.max_memory_tokens

        for mem in memories:
            content = mem.summary or mem.content[:100]
            # 粗略估算：1 token ≈ 4 字符
            content_tokens = len(content) // 4

            if current_tokens + content_tokens > max_tokens:
                break

            parts.append(f"- {content}")
            current_tokens += content_tokens

        parts.append("</memory_context>")

        return "\n".join(parts)

    def _inject_memory(
        self,
        messages: List[Dict[str, Any]],
        memory_context: str,
    ) -> List[Dict[str, Any]]:
        """将记忆注入到消息列表.

        策略：将记忆上下文追加到第一条用户消息中，避免创建多个 system 消息。

        Args:
            messages: 原始消息列表
            memory_context: 记忆上下文

        Returns:
            注入后的消息列表
        """
        if not memory_context:
            return messages

        # 创建注入的消息
        injected_messages = []
        memory_inserted = False

        for msg in messages:
            # 将记忆追加到第一条用户消息中
            if not memory_inserted and msg.get("role") == "user":
                original_content = msg.get("content", "")
                injected_messages.append({
                    "role": "user",
                    "content": f"{memory_context}\n\n{original_content}",
                })
                memory_inserted = True
            else:
                injected_messages.append(msg)

        # 如果没有用户消息，在末尾追加
        if not memory_inserted:
            injected_messages.append({
                "role": "user",
                "content": memory_context,
            })

        return injected_messages

    def _build_metadata(self, session_id: str, memory_context: str) -> ContextMetadata:
        """构建上下文元数据.

        Args:
            session_id: 会话ID
            memory_context: 记忆上下文

        Returns:
            上下文元数据
        """
        metadata = ContextMetadata(session_id=session_id)

        if self.memory_manager:
            # 获取短期消息数量
            metadata.short_term_message_count = (
                self.memory_manager.short_term.get_message_count(session_id)
            )

            # 获取长期记忆数量
            metadata.long_term_memory_count = (
                self.memory_manager.long_term.get_memory_count()
            )

            # 检查是否有记忆上下文
            metadata.has_memory_context = bool(memory_context)
            if memory_context:
                # 估算注入的记忆数量（通过计算 "- " 前缀）
                metadata.memory_count = memory_context.count("\n- ")

        return metadata
