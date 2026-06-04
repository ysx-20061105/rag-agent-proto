"""记忆系统模块.

提供对话上下文记忆功能，包括：
- 短期记忆：基于进程内存的会话级记忆
- 长期记忆：基于SQLite的持久化记忆
- 记忆管理：提取、降级、遗忘策略
"""

from .config import MemoryConfig, get_config, set_config
from .long_term import LongTermMemory
from .memory_manager import MemoryManager
from .models import Memory, MemoryType, Message, SessionMetadata
from .short_term import ShortTermMemory

__all__ = [
    # 核心类
    "MemoryManager",
    "ShortTermMemory",
    "LongTermMemory",
    # 数据模型
    "Memory",
    "MemoryType",
    "Message",
    "SessionMetadata",
    # 配置
    "MemoryConfig",
    "get_config",
    "set_config",
]
