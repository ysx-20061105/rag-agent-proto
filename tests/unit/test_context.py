"""上下文工程模块单元测试."""

import tempfile
import os

import pytest

from langchain_skills.context.types import BuildContext, ContextConfig, ContextMetadata
from langchain_skills.context.prompt import PromptBuilder
from langchain_skills.context.manager import ContextManager
from langchain_skills.memory import MemoryManager, MemoryConfig, Memory, MemoryType
from langchain_skills.memory.config import LongTermConfig


class TestContextTypes:
    """测试数据类型."""

    def test_context_config_creation(self):
        """测试 ContextConfig 创建."""
        config = ContextConfig()
        assert config.enable_memory_injection is True
        assert config.enable_tool_context is True
        assert config.max_memory_tokens == 2000
        assert config.memory_injection_position == "prefix"

    def test_context_metadata_creation(self):
        """测试 ContextMetadata 创建."""
        metadata = ContextMetadata(session_id="test-session")
        assert metadata.session_id == "test-session"
        assert metadata.memory_count == 0
        assert metadata.has_memory_context is False

    def test_build_context_creation(self):
        """测试 BuildContext 创建."""
        ctx = BuildContext(
            system_prompt="test prompt",
            memory_context="test memory",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert ctx.system_prompt == "test prompt"
        assert ctx.memory_context == "test memory"
        assert len(ctx.messages) == 1

    def test_build_context_to_dict(self):
        """测试 BuildContext 转换为字典."""
        ctx = BuildContext(
            system_prompt="test prompt",
            memory_context="test memory",
            messages=[{"role": "user", "content": "hello"}],
            metadata=ContextMetadata(session_id="session-1"),
        )
        data = ctx.to_dict()
        assert data["system_prompt"] == "test prompt"
        assert data["metadata"]["session_id"] == "session-1"


class TestPromptBuilder:
    """测试提示词构建器."""

    def test_build_base_prompt(self):
        """测试构建基础提示词."""
        builder = PromptBuilder()
        prompt = builder.build()
        assert "coding assistant" in prompt.lower()
        assert "skills" in prompt.lower()

    def test_build_with_memory(self):
        """测试构建包含记忆的提示词."""
        builder = PromptBuilder()
        prompt = builder.build(memory_summary="用户偏好：Python")
        assert "coding assistant" in prompt.lower()
        assert "用户偏好：Python" in prompt

    def test_build_rag_prompt(self):
        """测试构建 RAG 提示词."""
        builder = PromptBuilder()
        prompt = builder.build(rag_mode=True)
        assert "知识库问答助手" in prompt
        assert "RAG" in prompt

    def test_build_rag_with_memory(self):
        """测试构建包含记忆的 RAG 提示词."""
        builder = PromptBuilder()
        prompt = builder.build(memory_summary="已知事实：使用PostgreSQL", rag_mode=True)
        assert "知识库问答助手" in prompt
        assert "已知事实：使用PostgreSQL" in prompt


class TestContextManager:
    """测试上下文管理器."""

    def test_init(self):
        """测试初始化."""
        manager = ContextManager(memory_manager=None, skill_loader=None)
        assert manager.memory_manager is None
        assert manager.skill_loader is None

    def test_build_context_without_memory(self):
        """测试无记忆时构建上下文."""
        manager = ContextManager(memory_manager=None, skill_loader=None)
        base_messages = [{"role": "user", "content": "hello"}]

        ctx = manager.build_context(
            session_id="session-1",
            user_message="hello",
            base_messages=base_messages,
        )

        assert ctx.system_prompt is not None
        assert ctx.messages == base_messages
        assert ctx.metadata.has_memory_context is False

    def test_build_context_with_memory(self):
        """测试有记忆时构建上下文."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )
            memory_manager = MemoryManager(config)

            # 保存一些记忆
            memory_manager.long_term.save_memory(Memory(
                session_id="session-1",
                memory_type=MemoryType.PREFERENCE,
                content="用户喜欢Python编程",
                importance_score=0.8,
            ))

            manager = ContextManager(
                memory_manager=memory_manager,
                skill_loader=None,
            )

            base_messages = [{"role": "user", "content": "请用Python写代码"}]
            ctx = manager.build_context(
                session_id="session-1",
                user_message="请用Python写代码",
                base_messages=base_messages,
            )

            # 验证记忆上下文被注入到消息列表中
            assert ctx.metadata.has_memory_context is True
            assert "用户喜欢Python编程" in ctx.memory_context
            # 验证消息列表中包含记忆上下文（作为用户消息前缀）
            user_msg = [m for m in ctx.messages if m.get("role") == "user"]
            assert len(user_msg) > 0
            assert "用户喜欢Python编程" in user_msg[0]["content"]

            memory_manager.close()

    def test_inject_memory_position(self):
        """测试记忆注入位置."""
        manager = ContextManager(memory_manager=None, skill_loader=None)
        memory_context = "<memory_context>test</memory_context>"

        messages = [
            {"role": "assistant", "content": "previous response"},
            {"role": "user", "content": "new message"},
        ]

        injected = manager._inject_memory(messages, memory_context)

        # 记忆应该作为用户消息的前缀注入
        assert injected[0]["role"] == "assistant"
        assert injected[1]["role"] == "user"
        assert memory_context in injected[1]["content"]
        assert "new message" in injected[1]["content"]


class TestContextManagerIntegration:
    """测试上下文管理器集成."""

    def test_full_workflow(self):
        """测试完整工作流."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            config = MemoryConfig(
                long_term=LongTermConfig(db_path=db_path),
            )
            memory_manager = MemoryManager(config)

            # 开始会话并添加消息
            memory_manager.start_session("session-1")
            memory_manager.add_message("session-1", "user", "我喜欢Python")
            memory_manager.add_message("session-1", "assistant", "好的，我会用Python")

            # 保存偏好
            memory_manager.long_term.save_memory(Memory(
                session_id="session-1",
                memory_type=MemoryType.PREFERENCE,
                content="用户偏好Python",
                importance_score=0.8,
            ))

            manager = ContextManager(
                memory_manager=memory_manager,
                skill_loader=None,
            )

            # 构建上下文
            base_messages = [{"role": "user", "content": "请帮我写个脚本"}]
            ctx = manager.build_context(
                session_id="session-1",
                user_message="请帮我写个脚本",
                base_messages=base_messages,
            )

            # 验证记忆上下文被注入到消息列表
            assert ctx.metadata.has_memory_context is True
            assert "用户偏好Python" in ctx.memory_context
            # 验证消息列表中包含记忆上下文（作为用户消息的前缀）
            user_msg = [m for m in ctx.messages if m.get("role") == "user"]
            assert len(user_msg) > 0
            assert "用户偏好Python" in user_msg[0]["content"]
            assert ctx.metadata.session_id == "session-1"

            memory_manager.close()
