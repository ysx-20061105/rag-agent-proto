"""记忆系统单元测试."""

import os
import tempfile
from datetime import datetime, timedelta

import pytest

from langchain_skills.memory.config import MemoryConfig, ShortTermConfig, LongTermConfig, ForgettingConfig
from langchain_skills.memory.models import Memory, MemoryType, Message, SessionMetadata
from langchain_skills.memory.short_term import ShortTermMemory
from langchain_skills.memory.long_term import LongTermMemory
from langchain_skills.memory.memory_manager import MemoryManager, ForgettingStrategy, MemoryExtractor


class TestMemoryModels:
    """测试数据模型."""

    def test_memory_creation(self):
        """测试Memory创建."""
        memory = Memory(
            session_id="test-session",
            memory_type=MemoryType.CONVERSATION,
            content="测试内容",
            importance_score=0.7,
        )

        assert memory.session_id == "test-session"
        assert memory.memory_type == MemoryType.CONVERSATION
        assert memory.content == "测试内容"
        assert memory.importance_score == 0.7
        assert memory.id is not None

    def test_memory_to_dict(self):
        """测试Memory转换为字典."""
        memory = Memory(
            id="test-id",
            session_id="test-session",
            memory_type=MemoryType.SUMMARY,
            content="摘要内容",
            importance_score=0.8,
        )

        data = memory.to_dict()
        assert data["id"] == "test-id"
        assert data["session_id"] == "test-session"
        assert data["memory_type"] == "summary"
        assert data["content"] == "摘要内容"
        assert data["importance_score"] == 0.8

    def test_memory_from_dict(self):
        """测试从字典创建Memory."""
        data = {
            "id": "test-id",
            "session_id": "test-session",
            "memory_type": "fact",
            "content": "事实内容",
            "importance_score": 0.9,
        }

        memory = Memory.from_dict(data)
        assert memory.id == "test-id"
        assert memory.memory_type == MemoryType.FACT
        assert memory.content == "事实内容"

    def test_message_creation(self):
        """测试Message创建."""
        message = Message(role="user", content="用户消息")

        assert message.role == "user"
        assert message.content == "用户消息"
        assert message.timestamp is not None

    def test_session_metadata_creation(self):
        """测试SessionMetadata创建."""
        session = SessionMetadata(
            session_id="test-session",
            user_id="user-123",
            message_count=10,
        )

        assert session.session_id == "test-session"
        assert session.user_id == "user-123"
        assert session.message_count == 10
        assert session.started_at is not None


class TestShortTermMemory:
    """测试短期记忆."""

    def test_add_message(self):
        """测试添加消息."""
        config = ShortTermConfig(max_messages=10)
        memory = ShortTermMemory(config)

        memory.add_message("session-1", "user", "你好")
        memory.add_message("session-1", "assistant", "你好！")

        messages = memory.get_messages("session-1")
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_max_messages_limit(self):
        """测试最大消息数限制."""
        config = ShortTermConfig(max_messages=5)
        memory = ShortTermMemory(config)

        for i in range(10):
            memory.add_message("session-1", "user", f"消息 {i}")

        messages = memory.get_messages("session-1")
        assert len(messages) == 5
        # 应该保留最新的消息
        assert messages[0].content == "消息 5"

    def test_get_context_window(self):
        """测试获取上下文窗口."""
        memory = ShortTermMemory()

        memory.add_message("session-1", "user", "你好")
        memory.add_message("session-1", "assistant", "你好！有什么可以帮助你的？")

        context = memory.get_context_window("session-1")
        assert "用户: 你好" in context
        assert "助手: 你好！有什么可以帮助你的？" in context

    def test_clear_session(self):
        """测试清空会话."""
        memory = ShortTermMemory()

        memory.add_message("session-1", "user", "消息1")
        memory.add_message("session-2", "user", "消息2")

        memory.clear_session("session-1")

        assert memory.get_messages("session-1") == []
        assert len(memory.get_messages("session-2")) == 1

    def test_has_session(self):
        """测试检查会话是否存在."""
        memory = ShortTermMemory()

        assert not memory.has_session("session-1")

        memory.add_message("session-1", "user", "消息")
        assert memory.has_session("session-1")


class TestLongTermMemory:
    """测试长期记忆."""

    def test_init_db(self):
        """测试数据库初始化."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = LongTermConfig(db_path=db_path)

            memory = LongTermMemory(config)
            assert os.path.exists(db_path)
            memory.close()

    def test_save_and_get_memory(self):
        """测试保存和获取记忆."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = LongTermConfig(db_path=db_path)

            memory = LongTermMemory(config)

            # 保存记忆
            mem = Memory(
                id="test-id",
                session_id="session-1",
                memory_type=MemoryType.FACT,
                content="测试事实",
                importance_score=0.8,
            )
            memory.save_memory(mem)

            # 获取记忆
            retrieved = memory.get_memory("test-id")
            assert retrieved is not None
            assert retrieved.content == "测试事实"
            assert retrieved.importance_score == 0.8

            memory.close()

    def test_search_memories(self):
        """测试搜索记忆."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = LongTermConfig(db_path=db_path)

            memory = LongTermMemory(config)

            # 保存多条记忆
            for i in range(5):
                mem = Memory(
                    session_id="session-1",
                    memory_type=MemoryType.CONVERSATION,
                    content=f"测试消息 {i}",
                )
                memory.save_memory(mem)

            # 搜索
            results = memory.search_memories("测试")
            assert len(results) == 5

            memory.close()

    def test_cleanup_expired(self):
        """测试清理过期记忆."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = LongTermConfig(db_path=db_path)

            memory = LongTermMemory(config)

            # 保存一条过期记忆
            mem = Memory(
                id="expired-id",
                session_id="session-1",
                content="过期内容",
                expires_at=datetime.now() - timedelta(days=1),
            )
            memory.save_memory(mem)

            # 保存一条未过期记忆
            mem2 = Memory(
                id="valid-id",
                session_id="session-1",
                content="有效内容",
                expires_at=datetime.now() + timedelta(days=1),
            )
            memory.save_memory(mem2)

            # 清理
            count = memory.cleanup_expired()
            assert count == 1
            assert memory.get_memory("expired-id") is None
            assert memory.get_memory("valid-id") is not None

            memory.close()


class TestForgettingStrategy:
    """测试遗忘策略."""

    def test_should_forget_old_memory(self):
        """测试遗忘旧记忆."""
        config = MemoryConfig()
        strategy = ForgettingStrategy(config)

        # 创建一条旧记忆
        memory = Memory(
            created_at=datetime.now() - timedelta(days=60),
            importance_score=0.2,
            access_count=0,
        )

        assert strategy.should_forget(memory) is True

    def test_should_keep_important_memory(self):
        """测试保留重要记忆."""
        config = MemoryConfig()
        strategy = ForgettingStrategy(config)

        # 创建一条重要记忆
        memory = Memory(
            created_at=datetime.now(),
            importance_score=0.9,
            access_count=5,
        )

        assert strategy.should_forget(memory) is False

    def test_calculate_retention_score(self):
        """测试计算保留分数."""
        config = MemoryConfig()
        strategy = ForgettingStrategy(config)

        # 新的、重要的、常访问的记忆
        memory = Memory(
            created_at=datetime.now(),
            importance_score=0.8,
            access_count=10,
        )

        score = strategy.calculate_retention_score(memory)
        assert 0 <= score <= 1
        assert score > 0.5  # 应该有较高的保留分数


class TestMemoryExtractor:
    """测试记忆提取器."""

    def test_extract_summary(self):
        """测试提取摘要."""
        config = MemoryConfig()
        extractor = MemoryExtractor(config)

        messages = [
            Message(role="user", content="这是一个测试问题"),
            Message(role="assistant", content="这是一个测试回答"),
            Message(role="user", content="第二个问题"),
        ]

        summary = extractor.extract_summary(messages)
        assert summary is not None
        assert len(summary) > 0

    def test_extract_preferences(self):
        """测试提取偏好."""
        config = MemoryConfig()
        extractor = MemoryExtractor(config)

        messages = [
            Message(role="user", content="我喜欢使用Python"),
            Message(role="assistant", content="好的，我会用Python来帮助你"),
            Message(role="user", content="请用中文回复"),
        ]

        preferences = extractor.extract_preferences(messages)
        assert len(preferences) >= 1
        assert any("喜欢" in p.content for p in preferences)

    def test_calculate_importance(self):
        """测试计算重要性."""
        config = MemoryConfig()
        extractor = MemoryExtractor(config)

        # 普通内容
        score1 = extractor.calculate_importance("普通内容")
        assert 0.4 <= score1 <= 0.7

        # 包含代码的内容
        score2 = extractor.calculate_importance("```python\ndef test():\n    pass\n```")
        assert score2 > score1

        # 包含关键词的内容
        score3 = extractor.calculate_importance("这是一个重要问题，必须紧急处理")
        assert score3 > score1


class TestMemoryManager:
    """测试记忆管理器."""

    def test_init(self):
        """测试初始化."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )

            manager = MemoryManager(config)
            assert manager is not None
            manager.close()

    def test_session_lifecycle(self):
        """测试会话生命周期."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )

            manager = MemoryManager(config)

            # 开始会话
            manager.start_session("session-1", "user-123")

            # 添加消息
            manager.add_message("session-1", "user", "你好")
            manager.add_message("session-1", "assistant", "你好！")

            # 结束会话
            manager.end_session("session-1")

            # 验证会话已保存
            session = manager.long_term.get_session("session-1")
            assert session is not None
            assert session.user_id == "user-123"

            manager.close()

    def test_get_context(self):
        """测试获取上下文."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )

            manager = MemoryManager(config)

            manager.start_session("session-1")
            manager.add_message("session-1", "user", "你好")
            manager.add_message("session-1", "assistant", "你好！")

            context = manager.get_context("session-1")
            assert "用户: 你好" in context

            manager.close()

    def test_memory_stats(self):
        """测试记忆统计."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )

            manager = MemoryManager(config)

            stats = manager.get_memory_stats()
            assert "short_term_sessions" in stats
            assert "long_term_memories" in stats

            manager.close()
