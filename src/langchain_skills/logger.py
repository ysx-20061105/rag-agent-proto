"""日志配置模块.

提供统一的日志配置和上下文日志记录功能。
"""

import logging
import logging.handlers
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


# 默认日志配置
DEFAULT_LOG_DIR = "./logs"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10MB
DEFAULT_BACKUP_COUNT = 5


def setup_logging(
    log_dir: Optional[str] = None,
    log_level: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> logging.Logger:
    """设置日志配置.

    Args:
        log_dir: 日志目录，默认 ./logs
        log_level: 日志级别，默认 INFO
        max_bytes: 单个日志文件最大大小
        backup_count: 保留的日志文件数量

    Returns:
        配置好的根 Logger
    """
    log_dir = log_dir or os.getenv("LOG_DIR", DEFAULT_LOG_DIR)
    log_level = log_level or os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL)

    # 创建日志目录
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # 获取根 Logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 清除现有 handler
    root_logger.handlers.clear()

    # 创建 formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler - 只显示 WARNING 及以上级别，不干扰 CLI
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件 handler（按大小轮转）
    log_file = os.path.join(log_dir, "app.log")
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 Logger.

    Args:
        name: Logger 名称

    Returns:
        Logger 实例
    """
    return logging.getLogger(name)


class ContextLogger:
    """上下文日志记录器.

    用于记录上下文构建、记忆操作等详细日志，仅写入文件。
    """

    def __init__(self, name: str, log_dir: Optional[str] = None):
        """初始化上下文日志记录器.

        Args:
            name: Logger 名称
            log_dir: 日志目录
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        # 阻止日志向上传播到 root logger，避免在控制台显示
        self.logger.propagate = False

        self.log_dir = log_dir or os.getenv("LOG_DIR", DEFAULT_LOG_DIR)

        # 创建上下文日志文件
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        self.context_log_file = os.path.join(self.log_dir, "context.log")

        # 创建专用的文件 handler（仅写入文件）
        self.file_handler = logging.handlers.RotatingFileHandler(
            self.context_log_file,
            maxBytes=DEFAULT_MAX_BYTES,
            backupCount=DEFAULT_BACKUP_COUNT,
            encoding="utf-8",
        )
        self.file_handler.setLevel(logging.DEBUG)
        self.file_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        self.logger.addHandler(self.file_handler)

    def log_context_build(
        self,
        session_id: str,
        user_message: str,
        memory_count: int = 0,
        has_memory_context: bool = False,
    ) -> None:
        """记录上下文构建日志.

        Args:
            session_id: 会话ID
            user_message: 用户消息
            memory_count: 注入的记忆数量
            has_memory_context: 是否有记忆上下文
        """
        self.logger.info(
            f"[CONTEXT_BUILD] session={session_id} | "
            f"message={user_message[:50]}... | "
            f"memory_count={memory_count} | "
            f"has_memory={has_memory_context}"
        )

    def log_memory_operation(
        self,
        operation: str,
        session_id: str,
        details: str = "",
    ) -> None:
        """记录记忆操作日志.

        Args:
            operation: 操作类型 (add/search/extract/forget)
            session_id: 会话ID
            details: 额外详情
        """
        self.logger.info(
            f"[MEMORY_{operation.upper()}] session={session_id} | {details}"
        )

    def log_tool_call(
        self,
        tool_name: str,
        args: dict,
        result: str,
        success: bool,
    ) -> None:
        """记录工具调用日志.

        Args:
            tool_name: 工具名称
            args: 工具参数
            result: 工具结果
            success: 是否成功
        """
        status = "OK" if success else "FAILED"
        result_preview = result[:100] if result else ""
        self.logger.info(
            f"[TOOL_{status}] {tool_name} | "
            f"args={args} | "
            f"result={result_preview}"
        )

    def log_agent_call(
        self,
        session_id: str,
        message: str,
        response_length: int = 0,
    ) -> None:
        """记录 Agent 调用日志.

        Args:
            session_id: 会话ID
            message: 用户消息
            response_length: 响应长度
        """
        self.logger.info(
            f"[AGENT_CALL] session={session_id} | "
            f"message={message[:50]}... | "
            f"response_length={response_length}"
        )


# 全局上下文日志记录器
_context_logger: Optional[ContextLogger] = None


def get_context_logger(log_dir: Optional[str] = None) -> ContextLogger:
    """获取全局上下文日志记录器.

    Args:
        log_dir: 日志目录

    Returns:
        ContextLogger 实例
    """
    global _context_logger
    if _context_logger is None:
        _context_logger = ContextLogger("langchain_skills.context", log_dir)
    return _context_logger
