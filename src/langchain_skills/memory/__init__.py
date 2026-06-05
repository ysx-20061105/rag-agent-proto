"""记忆系统模块.

提供对话上下文记忆功能，包括：
- 短期记忆：基于进程内存的会话级记忆
- 长期记忆：基于SQLite的持久化记忆
- 记忆管理：提取、降级、遗忘策略
- 记忆提取Agent：基于LLM的智能记忆提取
"""

from .config import MemoryConfig, ExtractionAgentConfig, get_config, set_config
from .extractor_agent import MemoryExtractorAgent, ExtractionResult
from .long_term import LongTermMemory
from .memory_manager import MemoryManager
from .models import Memory, MemoryType, Message, SessionMetadata
from .short_term import ShortTermMemory

__all__ = [
    # 核心类
    "MemoryManager",
    "ShortTermMemory",
    "LongTermMemory",
    "MemoryExtractorAgent",
    # 数据模型
    "Memory",
    "MemoryType",
    "Message",
    "SessionMetadata",
    "ExtractionResult",
    # 配置
    "MemoryConfig",
    "ExtractionAgentConfig",
    "get_config",
    "set_config",
]
