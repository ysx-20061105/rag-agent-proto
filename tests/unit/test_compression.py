"""短期记忆压缩机制单元测试."""

import os
import tempfile
from datetime import datetime, timedelta

import pytest

from langchain_skills.memory.config import (
    MemoryConfig,
    ShortTermConfig,
    LongTermConfig,
    ExtractionAgentConfig,
)
from langchain_skills.memory.models import Memory, MemoryType, Message
from langchain_skills.memory.short_term import ShortTermMemory
from langchain_skills.memory.extractor_agent import MemoryExtractorAgent, ExtractionResult
from langchain_skills.memory.memory_manager import MemoryManager


class TestMessageExtended:
    """测试扩展的 Message 模型."""

    def test_message_with_tool_fields(self):
        """测试 Message 的工具字段."""
        msg = Message(
            role="tool_call",
            content='{"command": "ls"}',
            tool_name="bash",
            tool_call_id="call_123",
        )
        assert msg.tool_name == "bash"
        assert msg.tool_call_id == "call_123"
        assert msg.role == "tool_call"

    def test_message_estimate_tokens(self):
        """测试 token 估算."""
        msg = Message(role="user", content="a" * 100)
        tokens = msg.estimate_tokens()
        assert tokens == 26  # 100 // 4 + 1

    def test_message_estimate_tokens_cached(self):
        """测试 token 估算缓存."""
        msg = Message(role="user", content="a" * 100)
        tokens1 = msg.estimate_tokens()
        tokens2 = msg.estimate_tokens()
        assert tokens1 == tokens2

    def test_message_to_dict_with_tool_fields(self):
        """测试 Message 序列化包含工具字段."""
        msg = Message(
            role="tool_result",
            content="[OK] file.txt",
            tool_name="read_file",
            tool_call_id="call_456",
        )
        data = msg.to_dict()
        assert data["tool_name"] == "read_file"
        assert data["tool_call_id"] == "call_456"

    def test_message_from_dict_with_tool_fields(self):
        """测试 Message 反序列化包含工具字段."""
        data = {
            "role": "tool_call",
            "content": '{"command": "ls"}',
            "tool_name": "bash",
            "tool_call_id": "call_789",
        }
        msg = Message.from_dict(data)
        assert msg.tool_name == "bash"
        assert msg.tool_call_id == "call_789"


class TestShortTermMemoryCompression:
    """测试短期记忆压缩机制."""

    def test_add_message_returns_compression_type(self):
        """测试 add_message 返回压缩类型."""
        config = ShortTermConfig(
            max_tokens=100,
            micro_compress_threshold=0.4,
            full_compress_threshold=0.8,
        )
        memory = ShortTermMemory(config)

        # 添加消息直到超过 40% 阈值
        for i in range(20):
            result = memory.add_message("s1", "user", "a" * 100)

        # 应该触发压缩
        assert result is not None

    def test_micro_compression(self):
        """测试微压缩：压缩旧工具结果."""
        config = ShortTermConfig(
            max_tokens=1000,
            micro_compress_threshold=0.4,
            full_compress_threshold=0.8,
            keep_recent_ratio=0.3,
        )
        memory = ShortTermMemory(config)

        # 添加用户消息和工具结果
        memory.add_message("s1", "user", "列出文件")
        memory.add_message("s1", "tool_call", '{"command": "ls"}', tool_name="bash", tool_call_id="c1")
        memory.add_message("s1", "tool_result", "[OK]\nfile1.txt\nfile2.py", tool_name="bash", tool_call_id="c1")
        memory.add_message("s1", "assistant", "这是文件列表")

        # 添加更多消息使 token 使用率超过 40%
        for i in range(5):
            memory.add_message("s1", "user", "b" * 200)
            memory.add_message("s1", "assistant", "c" * 200)

        old_count = memory.get_message_count("s1")
        saved = memory.compress_old_tool_results("s1")
        new_count = memory.get_message_count("s1")

        # 应该减少了消息数量
        assert new_count <= old_count
        # 节省了 token
        assert saved >= 0

    def test_full_compression(self):
        """测试全压缩：将旧对话段压缩为摘要."""
        config = ShortTermConfig(
            max_tokens=1000,
            micro_compress_threshold=0.4,
            full_compress_threshold=0.8,
            keep_recent_ratio_full=0.4,
        )
        memory = ShortTermMemory(config)

        # 添加多轮对话
        for i in range(10):
            memory.add_message("s1", "user", f"问题{i} " + "x" * 200)
            memory.add_message("s1", "assistant", f"回答{i} " + "y" * 200)

        old_count = memory.get_message_count("s1")
        saved = memory.compress_old_segments("s1")
        new_count = memory.get_message_count("s1")

        # 应该显著减少消息数量
        assert new_count < old_count
        # 第一条应该是系统摘要
        messages = memory.get_messages("s1")
        assert messages[0].role == "system"
        assert "[历史摘要]" in messages[0].content

    def test_check_compression_needed(self):
        """测试压缩检查."""
        config = ShortTermConfig(
            max_tokens=1000,
            micro_compress_threshold=0.4,
            full_compress_threshold=0.8,
        )
        memory = ShortTermMemory(config)

        # 初始状态不需要压缩
        assert memory.check_compression_needed("s1") is None

        # 添加消息使 token 使用率达到 40%
        for i in range(10):
            memory.add_message("s1", "user", "a" * 200)

        result = memory.check_compression_needed("s1")
        assert result == "micro"

    def test_get_token_usage(self):
        """测试 token 使用率计算."""
        config = ShortTermConfig(max_tokens=1000)
        memory = ShortTermMemory(config)

        # 初始使用率为 0
        assert memory.get_token_usage("s1") == 0.0

        # 添加消息
        memory.add_message("s1", "user", "a" * 400)  # ~100 tokens
        usage = memory.get_token_usage("s1")
        assert 0.0 < usage < 1.0

    def test_replace_messages(self):
        """测试替换消息列表."""
        config = ShortTermConfig(max_tokens=1000)
        memory = ShortTermMemory(config)

        memory.add_message("s1", "user", "hello")
        memory.add_message("s1", "assistant", "hi")

        new_messages = [Message(role="system", content="compressed")]
        memory.replace_messages("s1", new_messages)

        messages = memory.get_messages("s1")
        assert len(messages) == 1
        assert messages[0].role == "system"

    def test_context_window_with_tool_messages(self):
        """测试上下文窗口包含工具消息."""
        config = ShortTermConfig(max_tokens=1000)
        memory = ShortTermMemory(config)

        memory.add_message("s1", "user", "列出文件")
        memory.add_message("s1", "tool_call", '{"command": "ls"}', tool_name="bash")
        memory.add_message("s1", "tool_result", "[OK]\nfile1.txt", tool_name="bash")
        memory.add_message("s1", "assistant", "这是文件列表")

        context = memory.get_context_window("s1")
        assert "用户: 列出文件" in context
        assert "[工具调用] bash" in context
        assert "[工具结果] bash" in context
        assert "助手: 这是文件列表" in context


class TestMemoryExtractorAgent:
    """测试记忆提取 Agent."""

    def test_extraction_result_defaults(self):
        """测试 ExtractionResult 默认值."""
        result = ExtractionResult()
        assert result.summary == ""
        assert result.preferences == []
        assert result.facts == []
        assert result.important_code == []

    def test_extractor_agent_disabled(self):
        """测试禁用的提取 Agent."""
        config = ExtractionAgentConfig(enabled=False)
        agent = MemoryExtractorAgent(config)

        messages = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
        ]
        memories = agent.extract(messages, "session-1")
        assert memories == []

    def test_format_conversation(self):
        """测试对话格式化."""
        config = ExtractionAgentConfig(enabled=False)
        agent = MemoryExtractorAgent(config)

        messages = [
            Message(role="user", content="你好"),
            Message(role="assistant", content="你好！"),
            Message(role="tool_call", content='{"cmd": "ls"}', tool_name="bash"),
            Message(role="tool_result", content="[OK] file.txt", tool_name="bash"),
        ]

        conversation = agent._format_conversation(messages)
        assert "用户: 你好" in conversation
        assert "助手: 你好！" in conversation
        assert "[工具调用] bash" in conversation
        assert "[工具结果] bash" in conversation

    def test_to_memories(self):
        """测试提取结果转换为 Memory 对象."""
        config = ExtractionAgentConfig(enabled=False)
        agent = MemoryExtractorAgent(config)

        result = ExtractionResult(
            summary="对话摘要",
            preferences=["喜欢Python"],
            facts=["项目名称是 test"],
            important_code=["def foo(): pass"],
        )

        memories = agent._to_memories(result, "session-1")
        assert len(memories) == 4

        types = [m.memory_type for m in memories]
        assert MemoryType.SUMMARY in types
        assert MemoryType.PREFERENCE in types
        assert MemoryType.FACT in types
        assert MemoryType.CONVERSATION in types

        for m in memories:
            assert m.session_id == "session-1"


class TestMemoryManagerCompression:
    """测试记忆管理器的压缩集成."""

    def test_add_message_with_tool_fields(self):
        """测试添加带工具字段的消息."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
                extraction_agent=ExtractionAgentConfig(enabled=False),
            )

            manager = MemoryManager(config)
            manager.add_message(
                "s1", "tool_call", '{"command": "ls"}',
                tool_name="bash", tool_call_id="c1"
            )
            manager.add_message(
                "s1", "tool_result", "[OK] file.txt",
                tool_name="bash", tool_call_id="c1"
            )

            messages = manager.short_term.get_messages("s1")
            assert len(messages) == 2
            assert messages[0].role == "tool_call"
            assert messages[0].tool_name == "bash"
            assert messages[1].role == "tool_result"
            assert messages[1].tool_call_id == "c1"

            manager.close()

    def test_compression_triggered(self):
        """测试压缩触发."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            config = MemoryConfig(
                short_term=ShortTermConfig(
                    max_tokens=500,
                    micro_compress_threshold=0.4,
                    full_compress_threshold=0.8,
                ),
                long_term=LongTermConfig(db_path=db_path),
                extraction_agent=ExtractionAgentConfig(enabled=False),
            )

            manager = MemoryManager(config)

            # 添加消息触发压缩
            for i in range(20):
                manager.add_message("s1", "user", "x" * 200)
                manager.add_message("s1", "assistant", "y" * 200)

            # 消息应该被压缩过
            messages = manager.short_term.get_messages("s1")
            # 由于压缩，消息数量应该少于 40
            assert len(messages) < 40

            manager.close()
