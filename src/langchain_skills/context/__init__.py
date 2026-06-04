"""上下文工程模块.

统一管理提示词、记忆、工具，动态构建上下文。
"""

from .manager import ContextManager
from .prompt import PromptBuilder
from .types import BuildContext, ContextConfig, ContextMetadata

__all__ = [
    # 核心类
    "ContextManager",
    "PromptBuilder",
    # 数据类型
    "BuildContext",
    "ContextConfig",
    "ContextMetadata",
]
