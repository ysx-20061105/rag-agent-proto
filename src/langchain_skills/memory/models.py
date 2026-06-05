"""记忆系统数据模型定义."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class MemoryType(Enum):
    """记忆类型枚举."""

    CONVERSATION = "conversation"  # 对话记忆
    SUMMARY = "summary"  # 摘要记忆
    PREFERENCE = "preference"  # 用户偏好
    FACT = "fact"  # 事实信息


@dataclass
class Memory:
    """记忆数据模型."""

    id: str = field(default_factory=lambda: str(uuid4()))
    session_id: str = ""
    memory_type: MemoryType = MemoryType.CONVERSATION
    content: str = ""
    summary: Optional[str] = None
    importance_score: float = 0.5  # 重要性评分 (0-1)
    access_count: int = 0
    last_accessed_at: Optional[datetime] = None
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "memory_type": self.memory_type.value,
            "content": self.content,
            "summary": self.summary,
            "importance_score": self.importance_score,
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at.isoformat() if self.last_accessed_at else None,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Memory":
        """从字典创建Memory实例."""
        return cls(
            id=data.get("id", str(uuid4())),
            session_id=data.get("session_id", ""),
            memory_type=MemoryType(data.get("memory_type", "conversation")),
            content=data.get("content", ""),
            summary=data.get("summary"),
            importance_score=data.get("importance_score", 0.5),
            access_count=data.get("access_count", 0),
            last_accessed_at=(
                datetime.fromisoformat(data["last_accessed_at"])
                if data.get("last_accessed_at")
                else None
            ),
            created_at=(
                datetime.fromisoformat(data["created_at"])
                if data.get("created_at")
                else datetime.now()
            ),
            expires_at=(
                datetime.fromisoformat(data["expires_at"])
                if data.get("expires_at")
                else None
            ),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Message:
    """消息数据模型."""

    role: str  # "user" | "assistant" | "tool_call" | "tool_result" | "system"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    token_estimate: Optional[int] = None

    def estimate_tokens(self) -> int:
        """估算消息的 token 数量（1 token ≈ 4 字符）."""
        if self.token_estimate is not None:
            return self.token_estimate
        self.token_estimate = len(self.content) // 4 + 1
        return self.token_estimate

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """从字典创建Message实例."""
        return cls(
            role=data.get("role", "user"),
            content=data.get("content", ""),
            timestamp=(
                datetime.fromisoformat(data["timestamp"])
                if data.get("timestamp")
                else datetime.now()
            ),
            metadata=data.get("metadata", {}),
            tool_name=data.get("tool_name"),
            tool_call_id=data.get("tool_call_id"),
        )


@dataclass
class SessionMetadata:
    """会话元数据."""

    session_id: str
    user_id: Optional[str] = None
    started_at: datetime = field(default_factory=datetime.now)
    ended_at: Optional[datetime] = None
    message_count: int = 0
    summary: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式."""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "message_count": self.message_count,
            "summary": self.summary,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionMetadata":
        """从字典创建SessionMetadata实例."""
        return cls(
            session_id=data.get("session_id", ""),
            user_id=data.get("user_id"),
            started_at=(
                datetime.fromisoformat(data["started_at"])
                if data.get("started_at")
                else datetime.now()
            ),
            ended_at=(
                datetime.fromisoformat(data["ended_at"])
                if data.get("ended_at")
                else None
            ),
            message_count=data.get("message_count", 0),
            summary=data.get("summary"),
            metadata=data.get("metadata", {}),
        )
