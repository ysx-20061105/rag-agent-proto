"""短期记忆管理模块.

基于进程内存的短期记忆实现，支持工具消息和两层压缩机制。
"""

import json
import logging
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Literal

from .config import ShortTermConfig, get_config
from .models import Message

logger = logging.getLogger(__name__)


class ShortTermMemory:
    """短期记忆管理.

    管理当前会话的消息历史，存储在进程内存中。
    支持 user/assistant/tool_call/tool_result/system 五种消息角色。
    """

    def __init__(self, config: Optional[ShortTermConfig] = None):
        """初始化短期记忆管理器.

        Args:
            config: 短期记忆配置，如未提供则使用全局配置.
        """
        self.config = config or get_config().short_term
        self._sessions: Dict[str, List[Message]] = defaultdict(list)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> Optional[Literal["micro", "full"]]:
        """添加消息到短期记忆.

        Args:
            session_id: 会话ID
            role: 消息角色 ("user" | "assistant" | "tool_call" | "tool_result" | "system")
            content: 消息内容
            tool_name: 工具名称（tool_call/tool_result 时使用）
            tool_call_id: 工具调用ID（tool_call/tool_result 时使用）

        Returns:
            需要的压缩类型："micro" | "full" | None
        """
        message = Message(
            role=role,
            content=content,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
        )
        self._sessions[session_id].append(message)

        # 超过最大消息数时截断最早的消息
        if len(self._sessions[session_id]) > self.config.max_messages:
            self._sessions[session_id] = self._sessions[session_id][
                -self.config.max_messages :
            ]

        # 检查是否需要压缩
        return self.check_compression_needed(session_id)

    def check_compression_needed(
        self, session_id: str
    ) -> Optional[Literal["micro", "full"]]:
        """检查是否需要压缩.

        Args:
            session_id: 会话ID

        Returns:
            需要的压缩类型："micro" | "full" | None
        """
        usage = self.get_token_usage(session_id)
        if usage >= self.config.full_compress_threshold:
            return "full"
        elif usage >= self.config.micro_compress_threshold:
            return "micro"
        return None

    def get_token_usage(self, session_id: str) -> float:
        """获取当前 token 使用率.

        Args:
            session_id: 会话ID

        Returns:
            token 使用率 (0.0 - 1.0+)
        """
        total_tokens = self.get_token_estimate(session_id)
        return total_tokens / self.config.max_tokens

    def get_messages(
        self, session_id: str, limit: Optional[int] = None
    ) -> List[Message]:
        """获取短期记忆中的消息.

        Args:
            session_id: 会话ID
            limit: 返回的消息数量限制

        Returns:
            消息列表
        """
        messages = self._sessions.get(session_id, [])
        if limit is not None:
            return messages[-limit:]
        return messages.copy()

    def get_message_count(self, session_id: str) -> int:
        """获取会话的消息数量.

        Args:
            session_id: 会话ID

        Returns:
            消息数量
        """
        return len(self._sessions.get(session_id, []))

    def replace_messages(self, session_id: str, messages: List[Message]) -> None:
        """替换会话的消息列表（用于压缩后）.

        Args:
            session_id: 会话ID
            messages: 新的消息列表
        """
        self._sessions[session_id] = messages

    def clear_session(self, session_id: str) -> None:
        """清空会话的短期记忆.

        Args:
            session_id: 会话ID
        """
        if session_id in self._sessions:
            del self._sessions[session_id]

    def get_context_window(self, session_id: str) -> str:
        """获取上下文窗口（用于注入到Agent）.

        将消息格式化为可注入到Agent上下文的字符串。

        Args:
            session_id: 会话ID

        Returns:
            格式化的上下文字符串
        """
        messages = self.get_messages(session_id)
        if not messages:
            return ""

        parts = []
        for msg in messages:
            if msg.role == "user":
                parts.append(f"用户: {msg.content}")
            elif msg.role == "assistant":
                parts.append(f"助手: {msg.content}")
            elif msg.role == "tool_call":
                parts.append(f"[工具调用] {msg.tool_name}: {msg.content[:100]}")
            elif msg.role == "tool_result":
                parts.append(f"[工具结果] {msg.tool_name}: {msg.content[:200]}")
            elif msg.role == "system":
                parts.append(f"[系统] {msg.content}")

        return "\n".join(parts)

    def get_recent_messages(
        self, session_id: str, count: int = 5
    ) -> List[Message]:
        """获取最近的消息.

        Args:
            session_id: 会话ID
            count: 获取的消息数量

        Returns:
            最近的消息列表
        """
        return self.get_messages(session_id, limit=count)

    def has_session(self, session_id: str) -> bool:
        """检查会话是否存在.

        Args:
            session_id: 会话ID

        Returns:
            会话是否存在
        """
        return session_id in self._sessions and len(self._sessions[session_id]) > 0

    def get_all_session_ids(self) -> List[str]:
        """获取所有会话ID.

        Returns:
            会话ID列表
        """
        return list(self._sessions.keys())

    def get_token_estimate(self, session_id: str) -> int:
        """估算会话的token数量.

        Args:
            session_id: 会话ID

        Returns:
            估算的token数量
        """
        messages = self.get_messages(session_id)
        return sum(msg.estimate_tokens() for msg in messages)

    def compress_old_tool_results(
        self, session_id: str, keep_recent: Optional[int] = None
    ) -> int:
        """微压缩：将旧工具结果替换为简短摘要.

        保留最近的消息不变，将较早的 tool_call + tool_result 对压缩为摘要。

        Args:
            session_id: 会话ID
            keep_recent: 保留最近的消息数量，None 时按比例计算

        Returns:
            压缩的消息数量（减少的token数）
        """
        messages = self._sessions.get(session_id, [])
        if not messages:
            return 0

        if keep_recent is None:
            keep_recent = max(1, int(len(messages) * self.config.keep_recent_ratio))

        old_tokens = sum(msg.estimate_tokens() for msg in messages)
        keep_boundary = len(messages) - keep_recent
        old_part = messages[:keep_boundary]
        new_part = messages[keep_boundary:]

        compressed = []
        i = 0
        while i < len(old_part):
            msg = old_part[i]
            if msg.role == "tool_call":
                # 查找对应的 tool_result
                result_msg = None
                if i + 1 < len(old_part) and old_part[i + 1].role == "tool_result":
                    result_msg = old_part[i + 1]
                    i += 2
                else:
                    i += 1

                # 压缩为摘要
                tool_name = msg.tool_name or "unknown"
                if result_msg:
                    result_content = result_msg.content[:100]
                    summary = f"[已压缩] {tool_name}: {result_content}"
                else:
                    summary = f"[已压缩] {tool_name}: 执行完成"
                compressed.append(Message(role="system", content=summary))
            elif msg.role == "tool_result":
                # 单独的 tool_result（前面没有 tool_call），直接压缩
                tool_name = msg.tool_name or "unknown"
                summary = f"[已压缩] {tool_name}: {msg.content[:100]}"
                compressed.append(Message(role="system", content=summary))
                i += 1
            else:
                compressed.append(msg)
                i += 1

        self._sessions[session_id] = compressed + new_part
        new_tokens = sum(msg.estimate_tokens() for msg in self._sessions[session_id])
        return old_tokens - new_tokens

    def compress_old_segments(
        self, session_id: str, keep_recent: Optional[int] = None
    ) -> int:
        """全压缩：将旧对话段压缩为摘要段.

        保留最近的消息不变，将较早的消息压缩为一个摘要段。

        Args:
            session_id: 会话ID
            keep_recent: 保留最近的消息数量，None 时按比例计算

        Returns:
            压缩的消息数量（减少的token数）
        """
        messages = self._sessions.get(session_id, [])
        if not messages:
            return 0

        if keep_recent is None:
            keep_recent = max(1, int(len(messages) * self.config.keep_recent_ratio_full))

        old_tokens = sum(msg.estimate_tokens() for msg in messages)
        keep_boundary = len(messages) - keep_recent
        old_part = messages[:keep_boundary]
        new_part = messages[keep_boundary:]

        # 提取旧部分的关键信息生成摘要
        user_msgs = [m for m in old_part if m.role == "user"]
        assistant_msgs = [m for m in old_part if m.role == "assistant"]
        tool_msgs = [m for m in old_part if m.role in ("tool_call", "tool_result")]

        summary_parts = []
        if user_msgs:
            last_user = user_msgs[-1].content[:80]
            summary_parts.append(f"用户最后的问题: {last_user}")
        if assistant_msgs:
            last_assistant = assistant_msgs[-1].content[:80]
            summary_parts.append(f"助手最后的回答: {last_assistant}")
        if tool_msgs:
            tool_names = list({m.tool_name for m in tool_msgs if m.tool_name})
            if tool_names:
                summary_parts.append(f"使用的工具: {', '.join(tool_names)}")

        summary = f"[历史摘要] {' | '.join(summary_parts)}" if summary_parts else "[历史摘要] 之前的对话"
        summary_msg = Message(role="system", content=summary)

        self._sessions[session_id] = [summary_msg] + new_part
        new_tokens = sum(msg.estimate_tokens() for msg in self._sessions[session_id])
        return old_tokens - new_tokens
