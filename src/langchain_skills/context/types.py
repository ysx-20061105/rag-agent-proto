"""上下文工程模块数据类型定义."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ContextConfig:
    """上下文配置."""

    enable_memory_injection: bool = True  # 是否注入记忆
    enable_tool_context: bool = True  # 是否注入工具上下文
    max_memory_tokens: int = 2000  # 记忆最大token数
    memory_injection_position: str = "prefix"  # prefix | suffix


@dataclass
class ContextMetadata:
    """上下文元数据."""

    session_id: str = ""
    memory_count: int = 0  # 注入的记忆数量
    long_term_memory_count: int = 0  # 长期记忆数量
    short_term_message_count: int = 0  # 短期消息数量
    has_memory_context: bool = False  # 是否有记忆上下文


@dataclass
class BuildContext:
    """构建的上下文."""

    system_prompt: str  # 动态系统提示词
    memory_context: str  # 记忆上下文（用于注入消息）
    messages: List  # LangChain Message 列表
    metadata: ContextMetadata = field(default_factory=ContextMetadata)

    def get_injected_messages(self) -> List:
        """获取消息列表."""
        return self.messages

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式."""
        return {
            "system_prompt": self.system_prompt,
            "memory_context": self.memory_context,
            "messages": [str(msg) for msg in self.messages],  # 转换为字符串表示
            "metadata": {
                "session_id": self.metadata.session_id,
                "memory_count": self.metadata.memory_count,
                "has_memory_context": self.metadata.has_memory_context,
            },
        }
