"""记忆系统配置管理."""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ShortTermConfig:
    """短期记忆配置."""

    max_messages: int = 50  # 最大消息数
    max_tokens: int = 10000  # 最大token数
    micro_compress_threshold: float = 0.4  # 微压缩触发阈值（token使用率）
    full_compress_threshold: float = 0.8  # 全压缩触发阈值（token使用率）
    keep_recent_ratio: float = 0.3  # 微压缩时保留最近消息比例
    keep_recent_ratio_full: float = 0.4  # 全压缩时保留最近消息比例


@dataclass
class LongTermConfig:
    """长期记忆配置."""

    db_path: str = "./memory.db"  # SQLite数据库路径
    max_memories: int = 1000  # 最大记忆数


@dataclass
class ForgettingConfig:
    """遗忘策略配置."""

    decay_rate: float = 0.1  # 时间衰减率
    min_importance: float = 0.3  # 最低重要性阈值
    max_age_days: int = 30  # 最大保留天数


@dataclass
class ExtractionConfig:
    """记忆提取配置."""

    auto_extract: bool = True  # 自动提取
    extract_threshold: int = 10  # 提取阈值（消息数）
    summary_max_length: int = 500  # 摘要最大长度


@dataclass
class ExtractionAgentConfig:
    """记忆提取Agent配置."""

    api_key: Optional[str] = None  # 默认使用主Agent的key
    base_url: Optional[str] = None  # 可选代理地址
    model: str = "claude-haiku-4-5-20250414"  # 默认轻量模型
    max_extract_tokens: int = 1000  # 提取结果最大token
    enabled: bool = True


@dataclass
class MemoryConfig:
    """记忆系统主配置."""

    short_term: ShortTermConfig = field(default_factory=ShortTermConfig)
    long_term: LongTermConfig = field(default_factory=LongTermConfig)
    forgetting: ForgettingConfig = field(default_factory=ForgettingConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    extraction_agent: ExtractionAgentConfig = field(default_factory=ExtractionAgentConfig)

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        """从环境变量创建配置."""
        return cls(
            short_term=ShortTermConfig(
                max_messages=int(os.getenv("MEMORY_MAX_MESSAGES", "50")),
                max_tokens=int(os.getenv("MEMORY_MAX_TOKENS", "10000")),
                micro_compress_threshold=float(os.getenv("MEMORY_MICRO_COMPRESS_THRESHOLD", "0.4")),
                full_compress_threshold=float(os.getenv("MEMORY_FULL_COMPRESS_THRESHOLD", "0.8")),
            ),
            long_term=LongTermConfig(
                db_path=os.getenv("MEMORY_DB_PATH", "./memory.db"),
                max_memories=int(os.getenv("MEMORY_MAX_MEMORIES", "1000")),
            ),
            forgetting=ForgettingConfig(
                decay_rate=float(os.getenv("MEMORY_DECAY_RATE", "0.1")),
                min_importance=float(os.getenv("MEMORY_MIN_IMPORTANCE", "0.3")),
                max_age_days=int(os.getenv("MEMORY_MAX_AGE_DAYS", "30")),
            ),
            extraction=ExtractionConfig(
                auto_extract=os.getenv("MEMORY_AUTO_EXTRACT", "true").lower() == "true",
                extract_threshold=int(os.getenv("MEMORY_EXTRACT_THRESHOLD", "10")),
                summary_max_length=int(os.getenv("MEMORY_SUMMARY_MAX_LENGTH", "500")),
            ),
            extraction_agent=ExtractionAgentConfig(
                api_key=os.getenv("MEMORY_EXTRACTOR_API_KEY"),
                base_url=os.getenv("MEMORY_EXTRACTOR_BASE_URL"),
                model=os.getenv("MEMORY_EXTRACTOR_MODEL", "claude-haiku-4-5-20250414"),
                enabled=os.getenv("MEMORY_EXTRACTOR_ENABLED", "true").lower() == "true",
            ),
        )


# 全局配置实例
_config: Optional[MemoryConfig] = None


def get_config() -> MemoryConfig:
    """获取或创建全局配置实例."""
    global _config
    if _config is None:
        _config = MemoryConfig.from_env()
    return _config


def set_config(config: MemoryConfig) -> None:
    """设置全局配置实例."""
    global _config
    _config = config
