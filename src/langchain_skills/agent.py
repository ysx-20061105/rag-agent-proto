"""
LangChain Skills Agent 主体

使用 LangChain 1.0 的 create_agent API 实现 Skills Agent，演示三层加载机制：
- Level 1: 启动时将 Skills 元数据注入 system_prompt
- Level 2: load_skill tool 加载详细指令
- Level 3: bash tool 执行脚本

与 claude-agent-sdk 实现的对比：
- claude-agent-sdk: setting_sources=["user", "project"] 自动处理
- LangChain 实现: 显式调用 SkillLoader，过程透明可见

流式输出支持：
- 支持 Extended Thinking 显示模型思考过程
- 事件级流式输出 (thinking / text / tool_call / tool_result)
"""

import json
import logging
import os
import warnings
from pathlib import Path
from typing import Optional, Iterator

# 抑制 Pydantic 序列化警告
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk

from .skill_loader import SkillLoader
from .tools import ALL_TOOLS, SkillAgentContext
from .stream import StreamEventEmitter, ToolCallTracker, is_success, DisplayLimits
from .rag.models import FusedResult
from .memory import MemoryManager, MemoryConfig
from .context import ContextManager, ContextConfig
from .logger import setup_logging, get_context_logger

# 初始化日志
logger = logging.getLogger(__name__)
context_logger = get_context_logger()


# 加载环境变量（override=True 确保 .env 文件覆盖系统环境变量）
load_dotenv(override=True)


# 默认配置
DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_TEMPERATURE = 1.0  # Extended Thinking 要求温度为 1.0
DEFAULT_THINKING_BUDGET = 10000


def get_anthropic_credentials() -> tuple[str | None, str | None]:
    """
    获取 Anthropic API 认证信息

    支持多种认证方式：
    1. ANTHROPIC_API_KEY - 标准 API Key
    2. ANTHROPIC_AUTH_TOKEN - 第三方代理认证 Token

    Returns:
        (api_key, base_url) 元组
    """
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    return api_key, base_url


def check_api_credentials() -> bool:
    """检查是否配置了 API 认证"""
    api_key, _ = get_anthropic_credentials()
    return api_key is not None


RAG_SYSTEM_PROMPT = """你是知识库问答助手，基于 RAG（检索增强生成）系统提供答案。

核心行为：
- 根据 <rag_context> 中的参考资料回答用户问题
- 每个引用片段带有编号 [1][2][3]...，在回答中标注来源编号
- 如果参考资料与问题相关，优先使用参考资料并标注引用
- 如果参考资料不充分或不相关，说明并基于自身知识补充
- 回答保持简洁准确，不要编造不存在的引用来源

引用格式示例：
根据文档 [1]，... 同时 [2] 中提到..."""


class LangChainSkillsAgent:
    """
    基于 LangChain 1.0 的 Skills Agent

    演示目的：展示 Skills 三层加载机制的底层原理

    使用示例：
        agent = LangChainSkillsAgent()

        # 查看 system prompt（展示 Level 1）
        print(agent.get_system_prompt())

        # 运行 agent
        for chunk in agent.stream("提取这篇公众号文章"):
            response = agent.get_last_response(chunk)
            if response:
                print(response)
    """

    def __init__(
        self,
        model: Optional[str] = None,
        skill_paths: Optional[list[Path]] = None,
        working_directory: Optional[Path] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        enable_thinking: bool = True,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        enable_memory: bool = True,
        memory_config: Optional[MemoryConfig] = None,
        context_config: Optional[ContextConfig] = None,
    ):
        """
        初始化 Agent

        Args:
            model: 模型名称，默认 claude-sonnet-4-5-20250929
            skill_paths: Skills 搜索路径
            working_directory: 工作目录
            max_tokens: 最大 tokens
            temperature: 温度参数 (启用 thinking 时强制为 1.0)
            enable_thinking: 是否启用 Extended Thinking
            thinking_budget: thinking 的 token 预算
            enable_memory: 是否启用记忆系统
            memory_config: 记忆系统配置
            context_config: 上下文工程配置
        """
        # 初始化日志
        setup_logging()
        logger.info("初始化 LangChainSkillsAgent")

        # thinking 配置
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget

        # 配置 (启用 thinking 时温度必须为 1.0)
        self.model_name = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens or int(os.getenv("MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
        if enable_thinking:
            self.temperature = 1.0  # Anthropic 要求启用 thinking 时温度为 1.0
        else:
            self.temperature = temperature or float(os.getenv("MODEL_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
        self.working_directory = working_directory or Path.cwd()

        # 初始化 SkillLoader
        self.skill_loader = SkillLoader(skill_paths)

        # Level 1: 构建 system prompt（将 Skills 元数据注入）
        self.system_prompt = self._build_system_prompt()

        # 初始化记忆系统
        self.memory_manager = None
        if enable_memory:
            self.memory_manager = MemoryManager(memory_config)
            logger.info("记忆系统已启用")

        # 创建上下文（供 tools 使用，包含 memory_manager）
        self.context = SkillAgentContext(
            skill_loader=self.skill_loader,
            working_directory=self.working_directory,
            memory_manager=self.memory_manager,
        )

        # 初始化上下文管理器
        self.context_manager = ContextManager(
            memory_manager=self.memory_manager,
            skill_loader=self.skill_loader,
            config=context_config,
        )

        # 创建 LangChain Agent
        self.agent = self._create_agent()

    def _build_system_prompt(self) -> str:
        """
        构建 system prompt

        这是 Level 1 的核心：将所有 Skills 的元数据注入到 system prompt。
        每个 skill 约 100 tokens，启动时一次性加载。
        """
        base_prompt = """You are a helpful coding assistant with access to specialized skills.

Your capabilities include:
- Loading and using specialized skills for specific tasks
- Executing bash commands and scripts
- Reading and writing files
- Following skill instructions to complete complex tasks

When a user request matches a skill's description, use the load_skill tool to get detailed instructions before proceeding."""

        return self.skill_loader.build_system_prompt(base_prompt)

    def set_rag_mode(self, enabled: bool = True) -> None:
        """切换 RAG 模式，重建 agent 使用 RAG 专用 system prompt.

        Args:
            enabled: True 进入 RAG 模式, False 退出.
        """
        if enabled:
            rag_base = RAG_SYSTEM_PROMPT
            self.system_prompt = self.skill_loader.build_system_prompt(rag_base)
        else:
            self.system_prompt = self._build_system_prompt()
        # 重建 agent 以应用新 prompt
        self.agent = self._create_agent()

    def _create_agent(self):
        """
        创建 LangChain Agent

        使用 LangChain 1.0 的 create_agent API:
        - model: 可以是字符串 ID 或 model 实例
        - tools: 工具列表
        - system_prompt: 系统提示（Level 1 注入 Skills 元数据）
        - context_schema: 上下文类型（供 ToolRuntime 使用）
        - checkpointer: 会话记忆

        Extended Thinking 支持:
        - 启用后可获取模型的思考过程
        - 温度必须为 1.0

        认证支持:
        - 支持 ANTHROPIC_API_KEY 或 ANTHROPIC_AUTH_TOKEN
        - 支持 ANTHROPIC_BASE_URL 第三方代理
        """
        # 获取认证信息
        api_key, base_url = get_anthropic_credentials()

        # 构建初始化参数
        init_kwargs = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # 添加认证参数（支持第三方代理）
        if api_key:
            init_kwargs["api_key"] = api_key
        if base_url:
            init_kwargs["base_url"] = base_url

        # Extended Thinking 配置（直接传递，避免 model_kwargs 警告）
        if self.enable_thinking:
            init_kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }

        # 初始化模型
        model = init_chat_model(
            model_provider="anthropic",
            model=self.model_name,
            **init_kwargs,
        )

        # 创建 Agent
        agent = create_agent(
            model=model,
            tools=ALL_TOOLS,
            system_prompt=self.system_prompt,
            context_schema=SkillAgentContext,
        )

        return agent

    def get_system_prompt(self) -> str:
        """
        获取当前 system prompt

        用于演示和调试，展示 Level 1 注入的内容。
        """
        return self.system_prompt

    def get_discovered_skills(self) -> list[dict]:
        """
        获取发现的 Skills 列表

        用于演示 Level 1 的 Skills 发现过程。
        """
        skills = self.skill_loader.scan_skills()
        return [
            {
                "name": s.name,
                "description": s.description,
                "path": str(s.skill_path),
            }
            for s in skills
        ]

    def invoke(self, message: str, thread_id: str = "default") -> dict:
        """
        同步调用 Agent

        Args:
            message: 用户消息
            thread_id: 会话 ID（用于多轮对话）

        Returns:
            Agent 响应
        """
        logger.info(f"调用 Agent: session={thread_id}, message={message[:50]}...")
        context_logger.log_agent_call(thread_id, message)

        # 记忆系统：添加用户消息
        if self.memory_manager:
            self.memory_manager.add_message(thread_id, "user", message)

        # 使用上下文管理器构建完整上下文（包含历史消息）
        ctx = self.context_manager.build_context(
            session_id=thread_id,
            user_message=message,
        )

        result = self.agent.invoke(
            {"messages": ctx.messages},
            context=self.context,
        )

        # 记忆系统：保存工具调用和结果
        if self.memory_manager:
            self._save_tool_messages_to_memory(result, thread_id)

        # 记忆系统：保存AI响应
        if self.memory_manager:
            response = self.get_last_response(result)
            if response:
                self.memory_manager.add_message(thread_id, "assistant", response)
                context_logger.log_agent_call(thread_id, message, len(response))

        return result

    def _save_tool_messages_to_memory(self, result: dict, thread_id: str) -> None:
        """从 agent 结果中提取工具消息并保存到短期记忆.

        Args:
            result: agent invoke 的结果
            thread_id: 会话 ID
        """
        if not self.memory_manager:
            return

        messages = result.get("messages", [])
        for msg in messages:
            # 处理包含 tool_calls 的 AIMessage
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_name = tc.get("name", "")
                    args = tc.get("args", {})
                    tool_id = tc.get("id", "")
                    self.memory_manager.add_message(
                        thread_id, "tool_call",
                        content=json.dumps(args, ensure_ascii=False)[:500],
                        tool_name=tool_name,
                        tool_call_id=tool_id,
                    )

            # 处理 ToolMessage
            if hasattr(msg, "type") and msg.type == "tool":
                tool_name = getattr(msg, "name", "unknown")
                content = str(getattr(msg, "content", ""))[:2000]
                tool_call_id = getattr(msg, "tool_call_id", "")
                self.memory_manager.add_message(
                    thread_id, "tool_result",
                    content=content,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                )

    def stream(self, message: str, thread_id: str = "default") -> Iterator[dict]:
        """
        流式调用 Agent (state 级别)

        Args:
            message: 用户消息
            thread_id: 会话 ID

        Yields:
            流式响应块 (完整状态更新)
        """
        for chunk in self.agent.stream(
            {"messages": [{"role": "user", "content": message}]},
            context=self.context,
            stream_mode="values",
        ):
            yield chunk

    def stream_events(self, message: str, thread_id: str = "default") -> Iterator[dict]:
        """
        事件级流式输出，支持 thinking 和 token 级流式

        Args:
            message: 用户消息
            thread_id: 会话 ID

        Yields:
            事件字典，格式如下:
            - {"type": "thinking", "content": "..."} - 思考内容片段
            - {"type": "text", "content": "..."} - 响应文本片段
            - {"type": "tool_call", "name": "...", "args": {...}} - 工具调用
            - {"type": "tool_result", "name": "...", "content": "...", "success": bool} - 工具结果
            - {"type": "done", "response": "..."} - 完成标记，包含完整响应
        """
        logger.info(f"流式调用 Agent: session={thread_id}, message={message[:50]}...")
        context_logger.log_agent_call(thread_id, message)

        emitter = StreamEventEmitter()
        tracker = ToolCallTracker()

        full_response = ""
        debug = os.getenv("SKILLS_DEBUG", "").lower() in ("1", "true", "yes")

        # 记忆系统：添加用户消息
        if self.memory_manager:
            self.memory_manager.add_message(thread_id, "user", message)

        # 使用上下文管理器构建完整上下文（包含历史消息）
        ctx = self.context_manager.build_context(
            session_id=thread_id,
            user_message=message,
        )
        logger.info(f"系统提示词：{ctx.system_prompt}")
        logger.info(f"记忆上下文：{ctx.memory_context}")
        logger.info(f"上下文：{ctx.messages}")

        # 使用 messages 模式获取 token 级流式
        try:
            for event in self.agent.stream(
                {"messages": ctx.messages},
                context=self.context,
                stream_mode="messages",
            ):
                # event 可能是 tuple(message, metadata) 或直接 message
                if isinstance(event, tuple) and len(event) >= 2:
                    chunk = event[0]
                else:
                    chunk = event

                if debug:
                    chunk_type = type(chunk).__name__
                    print(f"[DEBUG] Event: {chunk_type}")

                # 处理 AIMessageChunk / AIMessage
                if isinstance(chunk, (AIMessageChunk, AIMessage)):
                    # 处理 content
                    for ev in self._process_chunk_content(chunk, emitter, tracker):
                        if ev.type == "text":
                            full_response += ev.data.get("content", "")
                        if debug:
                            print(f"[DEBUG] Yielding: {ev.type}")
                        yield ev.data

                    # 处理 tool_calls (有些情况下在 chunk.tool_calls 中)
                    if hasattr(chunk, "tool_calls") and chunk.tool_calls:
                        for ev in self._process_tool_calls(chunk.tool_calls, emitter, tracker):
                            if debug:
                                print(f"[DEBUG] Yielding from tool_calls: {ev.type}")
                            # 记忆系统：保存工具调用到短期记忆
                            if self.memory_manager and ev.type == "tool_call":
                                self.memory_manager.add_message(
                                    thread_id, "tool_call",
                                    content=json.dumps(ev.data.get("args", {}), ensure_ascii=False)[:500],
                                    tool_name=ev.data.get("name", ""),
                                    tool_call_id=ev.data.get("id", ""),
                                )
                            yield ev.data

                # 处理 ToolMessage (工具执行结果)
                elif hasattr(chunk, "type") and chunk.type == "tool":
                    if debug:
                        tool_name = getattr(chunk, "name", "unknown")
                        print(f"[DEBUG] Processing tool result: {tool_name}")
                    for ev in self._process_tool_result(chunk, emitter, tracker):
                        if debug:
                            print(f"[DEBUG] Yielding: {ev.type}")
                        # 记忆系统：保存工具结果到短期记忆
                        if self.memory_manager and ev.type == "tool_result":
                            self.memory_manager.add_message(
                                thread_id, "tool_result",
                                content=ev.data.get("content", "")[:2000],
                                tool_name=ev.data.get("name", ""),
                            )
                        yield ev.data

            if debug:
                print("[DEBUG] Stream completed normally")

        except Exception as e:
            if debug:
                import traceback
                print(f"[DEBUG] Stream error: {e}")
                traceback.print_exc()
            # 发送错误事件让用户知道发生了什么
            yield emitter.error(str(e)).data
            raise

        # 记忆系统：保存AI响应
        if self.memory_manager and full_response:
            self.memory_manager.add_message(thread_id, "assistant", full_response)
            context_logger.log_agent_call(thread_id, message, len(full_response))

        logger.info(f"流式调用完成: session={thread_id}, response_length={len(full_response)}")

        # 发送完成事件
        yield emitter.done(full_response).data

    @staticmethod
    def format_rag_context(results: list[FusedResult]) -> str:
        """将 FusedResult 列表格式化为上下文文本.

        Args:
            results: RAG 检索融合结果列表.

        Returns:
            格式化的上下文字符串.
        """
        if not results:
            return ""

        parts = ["<rag_context>"]
        for i, r in enumerate(results, 1):
            title = r.h1_title or "未知来源"
            subtitle = f" - {r.h2_title}" if r.h2_title else ""
            parts.append(f"[{i}] {title}{subtitle}\n{r.content}")
        parts.append("</rag_context>")
        return "\n\n".join(parts)

    def stream_events_with_rag(
        self,
        message: str,
        rag_results: list[FusedResult],
        thread_id: str = "default",
    ) -> Iterator[dict]:
        """带 RAG 上下文的事件级流式输出.

        将 RAG 检索到的 chunks 作为参考资料注入消息，让 agent 基于知识库内容回答.

        Args:
            message: 用户原始消息.
            rag_results: RAG 混合检索结果列表.
            thread_id: 会话 ID.

        Yields:
            与 stream_events 相同格式的事件字典.
        """
        context = self.format_rag_context(rag_results)
        if context:
            augmented = (
                f"根据以下参考资料回答问题。如果参考资料不相关，请说明并基于自身知识回答。\n\n"
                f"{context}\n\n"
                f"用户问题：{message}"
            )
        else:
            augmented = message

        yield from self.stream_events(augmented, thread_id=thread_id)

    def _process_chunk_content(self, chunk, emitter: StreamEventEmitter, tracker: ToolCallTracker):
        """处理 chunk 的 content"""
        content = chunk.content

        if isinstance(content, str):
            if content:
                yield emitter.text(content)
                return

        blocks = None
        if hasattr(chunk, "content_blocks"):
            try:
                blocks = chunk.content_blocks
            except Exception:
                blocks = None

        if blocks is None:
            if isinstance(content, dict):
                blocks = [content]
            elif isinstance(content, list):
                blocks = content
            else:
                return

        for raw_block in blocks:
            block = raw_block
            if not isinstance(block, dict):
                if hasattr(block, "model_dump"):
                    block = block.model_dump()
                elif hasattr(block, "dict"):
                    block = block.dict()
                else:
                    continue

            block_type = block.get("type")

            if block_type in ("thinking", "reasoning"):
                thinking_text = block.get("thinking") or block.get("reasoning") or ""
                if thinking_text:
                    yield emitter.thinking(thinking_text)

            elif block_type == "text":
                text = block.get("text") or block.get("content") or ""
                if text:
                    yield emitter.text(text)

            elif block_type in ("tool_use", "tool_call"):
                tool_id = block.get("id", "")
                name = block.get("name", "")
                args = block.get("input") if block_type == "tool_use" else block.get("args")
                args_payload = args if isinstance(args, dict) else {}

                if tool_id:
                    tracker.update(tool_id, name=name, args=args_payload)
                    # 立即发送（显示"执行中"状态），参数可能尚不完整
                    if tracker.is_ready(tool_id):
                        tracker.mark_emitted(tool_id)
                        yield emitter.tool_call(name, args_payload, tool_id)

            elif block_type == "input_json_delta":
                # 累积 JSON 片段（args 分批到达）
                partial_json = block.get("partial_json", "")
                if partial_json:
                    tracker.append_json_delta(partial_json, block.get("index", 0))

            elif block_type == "tool_call_chunk":
                tool_id = block.get("id", "")
                name = block.get("name", "")
                if tool_id:
                    tracker.update(tool_id, name=name)
                partial_args = block.get("args", "")
                if isinstance(partial_args, str) and partial_args:
                    tracker.append_json_delta(partial_args, block.get("index", 0))

    def _handle_tool_use_block(self, block: dict, emitter: StreamEventEmitter, tracker: ToolCallTracker):
        """处理 tool_use 块 - 立即发送 tool_call 事件

        在收到 tool_use 时立即发送，让 CLI 可以显示"正在执行"状态。
        避免重复发送（同一 tool 可能通过多个路径到达）。
        """
        tool_id = block.get("id", "")
        if tool_id:
            name = block.get("name", "")
            args = block.get("input", {})
            args_payload = args if isinstance(args, dict) else {}

            tracker.update(tool_id, name=name, args=args_payload)
            if tracker.is_ready(tool_id):
                tracker.mark_emitted(tool_id)
                yield emitter.tool_call(name, args_payload, tool_id)

    def _process_tool_calls(self, tool_calls: list, emitter: StreamEventEmitter, tracker: ToolCallTracker):
        """处理 chunk.tool_calls - 立即发送 tool_call 事件

        避免重复发送（同一 tool 可能通过 tool_use block 已发送）。
        """
        for tc in tool_calls:
            tool_id = tc.get("id", "")
            if tool_id:
                name = tc.get("name", "")
                args = tc.get("args", {})
                args_payload = args if isinstance(args, dict) else {}

                tracker.update(tool_id, name=name, args=args_payload)
                if tracker.is_ready(tool_id):
                    tracker.mark_emitted(tool_id)
                    yield emitter.tool_call(name, args_payload, tool_id)

    def _process_tool_result(self, chunk, emitter: StreamEventEmitter, tracker: ToolCallTracker):
        """处理工具结果"""
        # 最终化：解析累积的 JSON 片段为 args
        tracker.finalize_all()

        # 发送所有工具调用的更新（参数现在是完整的）
        # CLI 会用 tool_id 去重和更新
        for info in tracker.get_all():
            yield emitter.tool_call(info.name, info.args, info.id)

        # 发送结果
        name = getattr(chunk, "name", "unknown")
        raw_content = str(getattr(chunk, "content", ""))
        content = raw_content[:DisplayLimits.TOOL_RESULT_MAX]
        if len(raw_content) > DisplayLimits.TOOL_RESULT_MAX:
            content += "\n... (truncated)"

        # 基于内容判断是否成功（统一使用 is_success）
        success = is_success(content)

        yield emitter.tool_result(name, content, success)

    def get_last_response(self, result: dict) -> str:
        """
        从结果中提取最后的 AI 响应文本

        Args:
            result: invoke 或 stream 的结果

        Returns:
            AI 响应文本
        """
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    return msg.content
                elif isinstance(msg.content, list):
                    # 处理多部分内容
                    text_parts = []
                    for part in msg.content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                        elif isinstance(part, str):
                            text_parts.append(part)
                    return "\n".join(text_parts)
        return ""

    def end_session(self, thread_id: str) -> None:
        """
        结束会话，触发记忆提取

        Args:
            thread_id: 会话 ID
        """
        if self.memory_manager:
            self.memory_manager.end_session(thread_id)

    def get_memory_stats(self) -> dict:
        """
        获取记忆统计信息

        Returns:
            统计信息字典
        """
        if self.memory_manager:
            return self.memory_manager.get_memory_stats()
        return {"short_term_sessions": 0, "long_term_memories": 0}

    def apply_forgetting(self) -> int:
        """
        应用遗忘策略

        Returns:
            清理的记忆数量
        """
        if self.memory_manager:
            return self.memory_manager.apply_forgetting()
        return 0


def create_skills_agent(
    model: Optional[str] = None,
    skill_paths: Optional[list[Path]] = None,
    working_directory: Optional[Path] = None,
    enable_thinking: bool = True,
    thinking_budget: int = DEFAULT_THINKING_BUDGET,
    enable_memory: bool = True,
    memory_config: Optional[MemoryConfig] = None,
    context_config: Optional[ContextConfig] = None,
) -> LangChainSkillsAgent:
    """
    便捷函数：创建 Skills Agent

    Args:
        model: 模型名称
        skill_paths: Skills 搜索路径
        working_directory: 工作目录
        enable_thinking: 是否启用 Extended Thinking
        thinking_budget: thinking 的 token 预算
        enable_memory: 是否启用记忆系统
        memory_config: 记忆系统配置
        context_config: 上下文工程配置

    Returns:
        配置好的 LangChainSkillsAgent 实例
    """
    return LangChainSkillsAgent(
        model=model,
        skill_paths=skill_paths,
        working_directory=working_directory,
        enable_thinking=enable_thinking,
        thinking_budget=thinking_budget,
        enable_memory=enable_memory,
        memory_config=memory_config,
        context_config=context_config,
    )
