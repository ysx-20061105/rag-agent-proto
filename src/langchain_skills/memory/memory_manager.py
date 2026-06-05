"""记忆管理器模块.

核心协调器，负责短期记忆和长期记忆的协调管理，
包括记忆提取、降级、遗忘策略和两层压缩机制。
"""

import logging
import math
import re
from datetime import datetime, timedelta
from typing import List, Optional, Literal

from .config import MemoryConfig, get_config
from .extractor_agent import MemoryExtractorAgent
from .long_term import LongTermMemory
from .models import Memory, MemoryType, Message, SessionMetadata
from .short_term import ShortTermMemory
from ..logger import get_context_logger

logger = logging.getLogger(__name__)
context_logger = get_context_logger()


class ForgettingStrategy:
    """遗忘策略.

    基于混合策略（时间衰减、访问频率、重要性评分）决定记忆保留。
    """

    def __init__(self, config: MemoryConfig):
        """初始化遗忘策略.

        Args:
            config: 记忆系统配置
        """
        self.config = config

    def calculate_retention_score(self, memory: Memory) -> float:
        """计算记忆保留分数.

        保留分数 = 重要性 × 时间衰减 × (1 + 访问频率因子)

        Args:
            memory: 记忆对象

        Returns:
            保留分数 (0-1)
        """
        # 重要性因子
        importance_factor = memory.importance_score

        # 时间衰减因子
        age_days = (datetime.now() - memory.created_at).days
        time_factor = math.exp(-self.config.forgetting.decay_rate * age_days)

        # 访问频率因子
        access_factor = math.log(memory.access_count + 1) / 10

        # 综合保留分数
        retention_score = importance_factor * time_factor * (1 + access_factor)

        return min(retention_score, 1.0)

    def should_forget(self, memory: Memory) -> bool:
        """判断是否应该遗忘.

        Args:
            memory: 记忆对象

        Returns:
            是否应该遗忘
        """
        # 检查是否已过期
        if memory.expires_at and memory.expires_at < datetime.now():
            return True

        # 检查保留分数是否低于阈值
        retention_score = self.calculate_retention_score(memory)
        if retention_score < self.config.forgetting.min_importance:
            return True

        # 检查是否超过最大保留天数
        age_days = (datetime.now() - memory.created_at).days
        if age_days > self.config.forgetting.max_age_days:
            return True

        return False


class MemoryExtractor:
    """记忆提取器.

    从对话中提取重要信息，生成摘要、偏好和事实记忆。
    """

    def __init__(self, config: MemoryConfig):
        """初始化记忆提取器.

        Args:
            config: 记忆系统配置
        """
        self.config = config

    def extract_summary(self, messages: List[Message]) -> str:
        """提取对话摘要.

        简单的摘要提取策略：取对话的关键信息。

        Args:
            messages: 消息列表

        Returns:
            对话摘要
        """
        if not messages:
            return ""

        # 简单策略：取最后几条用户消息作为摘要基础
        user_messages = [m for m in messages if m.role == "user"]
        if not user_messages:
            return ""

        # 取最后3条用户消息的关键信息
        recent_messages = user_messages[-3:]
        summary_parts = []

        for msg in recent_messages:
            # 截取前100个字符
            content = msg.content[:100]
            if len(msg.content) > 100:
                content += "..."
            summary_parts.append(content)

        return " | ".join(summary_parts)

    def extract_preferences(self, messages: List[Message]) -> List[Memory]:
        """提取用户偏好.

        识别对话中表达的偏好信息。

        Args:
            messages: 消息列表

        Returns:
            偏好记忆列表
        """
        preferences = []
        user_messages = [m for m in messages if m.role == "user"]

        # 偏好关键词模式
        preference_patterns = [
            r"我(喜欢|偏好|习惯|想要|希望|需要)",
            r"请(用|使用|采用)",
            r"不要(用|使用)",
            r"我(不喜欢|不想要|不想)",
        ]

        for msg in user_messages:
            for pattern in preference_patterns:
                if re.search(pattern, msg.content):
                    memory = Memory(
                        session_id="",
                        memory_type=MemoryType.PREFERENCE,
                        content=msg.content[:200],
                        importance_score=0.6,
                    )
                    preferences.append(memory)
                    break

        return preferences

    def extract_facts(self, messages: List[Message]) -> List[Memory]:
        """提取事实信息.

        识别对话中的事实性信息。

        Args:
            messages: 消息列表

        Returns:
            事实记忆列表
        """
        facts = []

        # 事实关键词模式
        fact_patterns = [
            r"我的(名字|邮箱|电话|地址|公司|职位)是",
            r"(项目|产品|系统)名称是",
            r"(版本|版本号)是",
        ]

        for msg in messages:
            for pattern in fact_patterns:
                if re.search(pattern, msg.content):
                    memory = Memory(
                        session_id="",
                        memory_type=MemoryType.FACT,
                        content=msg.content[:200],
                        importance_score=0.7,
                    )
                    facts.append(memory)
                    break

        return facts

    def calculate_importance(self, content: str) -> float:
        """计算内容重要性评分.

        Args:
            content: 内容文本

        Returns:
            重要性评分 (0-1)
        """
        score = 0.5  # 基础分

        # 长度因子：较长的内容通常更重要
        length_factor = min(len(content) / 500, 0.2)
        score += length_factor

        # 关键词因子
        important_keywords = [
            "重要", "关键", "核心", "必须", "紧急",
            "问题", "错误", "bug", "修复", "完成",
        ]
        keyword_count = sum(1 for kw in important_keywords if kw in content.lower())
        keyword_factor = min(keyword_count * 0.05, 0.2)
        score += keyword_factor

        # 代码因子：包含代码的内容通常更重要
        if "```" in content or "def " in content or "class " in content:
            score += 0.1

        return min(score, 1.0)


class MemoryManager:
    """记忆管理器.

    核心协调器，负责短期记忆和长期记忆的协调管理，
    包括两层压缩机制。
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        """初始化记忆管理器.

        Args:
            config: 记忆系统配置，如未提供则使用全局配置
        """
        self.config = config or get_config()
        self.short_term = ShortTermMemory(self.config.short_term)
        self.long_term = LongTermMemory(self.config.long_term)
        self.forgetting_strategy = ForgettingStrategy(self.config)
        self.extractor = MemoryExtractor(self.config)
        self.extraction_agent = MemoryExtractorAgent(self.config.extraction_agent)

        # 会话元数据缓存
        self._sessions: dict[str, SessionMetadata] = {}

    def start_session(
        self, session_id: str, user_id: Optional[str] = None
    ) -> None:
        """开始新会话.

        Args:
            session_id: 会话ID
            user_id: 用户ID（可选）
        """
        session = SessionMetadata(
            session_id=session_id,
            user_id=user_id,
        )
        self._sessions[session_id] = session
        self.long_term.save_session(session)
        logger.info(f"开始新会话: {session_id}")

    def end_session(self, session_id: str) -> None:
        """结束会话，触发记忆提取.

        Args:
            session_id: 会话ID
        """
        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.ended_at = datetime.now()
            session.message_count = self.short_term.get_message_count(session_id)

            # 提取记忆到长期存储
            if self.config.extraction.auto_extract:
                self.extract_to_long_term(session_id)

            # 保存会话元数据
            self.long_term.save_session(session)

            # 清理短期记忆
            self.short_term.clear_session(session_id)

            # 移除会话缓存
            del self._sessions[session_id]

            logger.info(f"结束会话: {session_id}")

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        """添加消息.

        Args:
            session_id: 会话ID
            role: 消息角色 ("user" | "assistant" | "tool_call" | "tool_result" | "system")
            content: 消息内容
            tool_name: 工具名称（tool_call/tool_result 时使用）
            tool_call_id: 工具调用ID（tool_call/tool_result 时使用）
        """
        compression_type = self.short_term.add_message(
            session_id, role, content, tool_name=tool_name, tool_call_id=tool_call_id
        )
        logger.debug(f"添加消息: session={session_id}, role={role}, length={len(content)}")

        # 处理压缩需求
        if compression_type == "full":
            logger.info(f"触发全压缩: session={session_id}")
            self._full_compress(session_id)
        elif compression_type == "micro":
            logger.info(f"触发微压缩: session={session_id}")
            self._micro_compress(session_id)

        # 如果是用户消息，检查是否需要提取（兼容旧逻辑）
        if role == "user":
            message_count = self.short_term.get_message_count(session_id)
            if message_count >= self.config.extraction.extract_threshold:
                if self.config.extraction.auto_extract:
                    logger.info(f"达到提取阈值，触发记忆提取: session={session_id}, count={message_count}")
                    self.extract_to_long_term(session_id)

    def _micro_compress(self, session_id: str) -> None:
        """微压缩：提取记忆到长期存储，然后压缩旧工具结果.

        Args:
            session_id: 会话ID
        """
        messages = self.short_term.get_messages(session_id)
        if not messages:
            return

        # 使用 LLM 提取记忆到长期存储
        extracted = self.extraction_agent.extract(messages, session_id)
        for memory in extracted:
            self.long_term.save_memory(memory)
            logger.debug(f"微压缩提取记忆: {memory.memory_type.value}: {memory.content[:50]}...")

        # 压缩旧工具结果
        saved_tokens = self.short_term.compress_old_tool_results(session_id)
        logger.info(f"微压缩完成: session={session_id}, 节省约 {saved_tokens} tokens")

        context_logger.log_memory_operation(
            "micro_compress", session_id,
            f"提取 {len(extracted)} 条记忆, 节省 {saved_tokens} tokens"
        )

    def _full_compress(self, session_id: str) -> None:
        """全压缩：提取记忆到长期存储，然后将旧对话段压缩为摘要.

        Args:
            session_id: 会话ID
        """
        messages = self.short_term.get_messages(session_id)
        if not messages:
            return

        # 使用 LLM 提取记忆到长期存储
        extracted = self.extraction_agent.extract(messages, session_id)
        for memory in extracted:
            self.long_term.save_memory(memory)
            logger.debug(f"全压缩提取记忆: {memory.memory_type.value}: {memory.content[:50]}...")

        # 压缩旧对话段
        saved_tokens = self.short_term.compress_old_segments(session_id)
        logger.info(f"全压缩完成: session={session_id}, 节省约 {saved_tokens} tokens")

        context_logger.log_memory_operation(
            "full_compress", session_id,
            f"提取 {len(extracted)} 条记忆, 节省 {saved_tokens} tokens"
        )

    def get_context(self, session_id: str) -> str:
        """获取上下文（短期 + 相关长期记忆）.

        Args:
            session_id: 会话ID

        Returns:
            格式化的上下文字符串
        """
        context_parts = []

        # 获取相关长期记忆
        messages = self.short_term.get_messages(session_id, limit=3)
        if messages:
            last_message = messages[-1]
            if last_message.role == "user":
                long_term_memories = self.search_relevant_memories(
                    last_message.content, limit=3
                )
                if long_term_memories:
                    context_parts.append("相关历史记忆：")
                    for mem in long_term_memories:
                        content = mem.summary or mem.content[:100]
                        context_parts.append(f"- {content}")

        # 获取短期记忆上下文
        short_term_context = self.short_term.get_context_window(session_id)
        if short_term_context:
            context_parts.append("当前对话：")
            context_parts.append(short_term_context)

        return "\n".join(context_parts)

    def extract_to_long_term(self, session_id: str) -> List[Memory]:
        """从短期记忆提取到长期记忆（使用规则提取器）.

        Args:
            session_id: 会话ID

        Returns:
            提取的记忆列表
        """
        logger.info(f"开始提取记忆: session={session_id}")
        context_logger.log_memory_operation("extract", session_id, "开始提取")

        messages = self.short_term.get_messages(session_id)
        if not messages:
            logger.debug(f"没有消息需要提取: session={session_id}")
            return []

        extracted_memories = []

        # 提取摘要
        summary = self.extractor.extract_summary(messages)
        if summary:
            summary_memory = Memory(
                session_id=session_id,
                memory_type=MemoryType.SUMMARY,
                content=summary,
                importance_score=0.6,
            )
            self.long_term.save_memory(summary_memory)
            extracted_memories.append(summary_memory)
            logger.debug(f"提取摘要: {summary[:50]}...")

        # 提取偏好
        preferences = self.extractor.extract_preferences(messages)
        for pref in preferences:
            pref.session_id = session_id
            self.long_term.save_memory(pref)
            extracted_memories.append(pref)
            logger.debug(f"提取偏好: {pref.content[:50]}...")

        # 提取事实
        facts = self.extractor.extract_facts(messages)
        for fact in facts:
            fact.session_id = session_id
            self.long_term.save_memory(fact)
            extracted_memories.append(fact)
            logger.debug(f"提取事实: {fact.content[:50]}...")

        logger.info(f"从会话 {session_id} 提取了 {len(extracted_memories)} 条记忆")
        context_logger.log_memory_operation(
            "extract", session_id, f"提取了 {len(extracted_memories)} 条记忆"
        )
        return extracted_memories

    def search_relevant_memories(
        self, query: str, limit: int = 5
    ) -> List[Memory]:
        """搜索相关长期记忆.

        Args:
            query: 搜索查询
            limit: 返回结果数量限制

        Returns:
            相关记忆列表
        """
        # 搜索所有类型的记忆
        memories = self.long_term.search_memories(query, limit=limit)

        # 更新访问信息
        for memory in memories:
            self.long_term.update_access(memory.id)

        logger.debug(f"搜索记忆: query={query[:30]}, found={len(memories)}")
        context_logger.log_memory_operation(
            "search", "", f"query={query[:30]}, found={len(memories)}"
        )

        return memories

    def load_to_short_term(
        self, session_id: str, query: str
    ) -> List[Memory]:
        """加载相关长期记忆到短期记忆.

        Args:
            session_id: 会话ID
            query: 搜索查询

        Returns:
            加载的记忆列表
        """
        relevant_memories = self.search_relevant_memories(query)

        # 将相关记忆作为上下文添加到短期记忆
        for memory in relevant_memories:
            content = f"[历史记忆] {memory.summary or memory.content[:100]}"
            self.short_term.add_message(session_id, "system", content)

        return relevant_memories

    def apply_forgetting(self) -> int:
        """应用遗忘策略.

        Returns:
            清理的记忆数量
        """
        logger.info("开始应用遗忘策略")
        context_logger.log_memory_operation("forget", "", "开始应用遗忘策略")

        # 先清理过期记忆
        expired_count = self.long_term.cleanup_expired()
        if expired_count > 0:
            logger.info(f"清理了 {expired_count} 条过期记忆")

        # 获取所有记忆并应用遗忘策略
        memories = self.long_term.get_memories_by_importance(
            min_importance=0.0, limit=1000
        )

        forgotten_count = 0
        for memory in memories:
            if self.forgetting_strategy.should_forget(memory):
                self.long_term.delete_memory(memory.id)
                forgotten_count += 1
                logger.debug(f"遗忘记忆: id={memory.id}, content={memory.content[:30]}...")

        total_forgotten = expired_count + forgotten_count
        if total_forgotten > 0:
            logger.info(f"已遗忘 {total_forgotten} 条记忆")
            context_logger.log_memory_operation(
                "forget", "", f"遗忘 {total_forgotten} 条记忆"
            )

        return total_forgotten

    def calculate_importance(self, content: str) -> float:
        """计算内容重要性评分.

        Args:
            content: 内容文本

        Returns:
            重要性评分 (0-1)
        """
        return self.extractor.calculate_importance(content)

    def get_memory_stats(self) -> dict:
        """获取记忆统计信息.

        Returns:
            统计信息字典
        """
        return {
            "short_term_sessions": len(self.short_term.get_all_session_ids()),
            "long_term_memories": self.long_term.get_memory_count(),
        }

    def close(self) -> None:
        """关闭资源."""
        self.long_term.close()

    def __enter__(self):
        """上下文管理器入口."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口."""
        self.close()
        return False
