"""短期记忆管理模块.

基于进程内存的短期记忆实现，使用LangGraph的InMemorySaver。
"""

from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

from .config import ShortTermConfig, get_config
from .models import Message


class ShortTermMemory:
    """短期记忆管理.

    管理当前会话的消息历史，存储在进程内存中。
    """

    def __init__(self, config: Optional[ShortTermConfig] = None):
        """初始化短期记忆管理器.

        Args:
            config: 短期记忆配置，如未提供则使用全局配置.
        """
        self.config = config or get_config().short_term
        self._sessions: Dict[str, List[Message]] = defaultdict(list)

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """添加消息到短期记忆.

        Args:
            session_id: 会话ID
            role: 消息角色 ("user" 或 "assistant")
            content: 消息内容
        """
        message = Message(role=role, content=content)
        self._sessions[session_id].append(message)

        # 如果超过最大消息数，移除最早的消息
        if len(self._sessions[session_id]) > self.config.max_messages:
            self._sessions[session_id] = self._sessions[session_id][
                -self.config.max_messages :
            ]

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
            role_label = "用户" if msg.role == "user" else "助手"
            parts.append(f"{role_label}: {msg.content}")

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
        """估算会话的token数量（粗略估计）.

        Args:
            session_id: 会话ID

        Returns:
            估算的token数量
        """
        messages = self.get_messages(session_id)
        total_chars = sum(len(msg.content) for msg in messages)
        # 粗略估计：1个token约等于4个字符
        return total_chars // 4
