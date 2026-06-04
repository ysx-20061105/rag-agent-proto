"""系统提示词管理模块."""

from typing import Optional


class PromptBuilder:
    """系统提示词构建器.

    动态构建系统提示词，支持注入 Skills 元数据和记忆摘要。
    """

    def __init__(self, skill_loader=None):
        """初始化提示词构建器.

        Args:
            skill_loader: Skill 加载器实例
        """
        self.skill_loader = skill_loader
        self._base_prompt: Optional[str] = None
        self._rag_prompt: Optional[str] = None

    @property
    def base_prompt(self) -> str:
        """获取基础提示词（延迟初始化）."""
        if self._base_prompt is None:
            self._base_prompt = self._build_base_prompt()
        return self._base_prompt

    @property
    def rag_prompt(self) -> str:
        """获取 RAG 模式提示词（延迟初始化）."""
        if self._rag_prompt is None:
            self._rag_prompt = self._build_rag_prompt()
        return self._rag_prompt

    def _build_base_prompt(self) -> str:
        """构建基础提示词."""
        return """You are a helpful coding assistant with access to specialized skills.

Your capabilities include:
- Loading and using specialized skills for specific tasks
- Executing bash commands and scripts
- Reading and writing files
- Following skill instructions to complete complex tasks

When a user request matches a skill's description, use the load_skill tool to get detailed instructions before proceeding."""

    def _build_rag_prompt(self) -> str:
        """构建 RAG 模式提示词."""
        return """你是知识库问答助手，基于 RAG（检索增强生成）系统提供答案。

核心行为：
- 根据 <rag_context> 中的参考资料回答用户问题
- 每个引用片段带有编号 [1][2][3]...，在回答中标注来源编号
- 如果参考资料与问题相关，优先使用参考资料并标注引用
- 如果参考资料不充分或不相关，说明并基于自身知识补充
- 回答保持简洁准确，不要编造不存在的引用来源

引用格式示例：
根据文档 [1]，... 同时 [2] 中提到..."""

    def build(self, memory_summary: str = "", rag_mode: bool = False) -> str:
        """动态构建系统提示词.

        Args:
            memory_summary: 记忆摘要（用户偏好、事实等）
            rag_mode: 是否使用 RAG 模式

        Returns:
            完整的系统提示词
        """
        # 选择基础提示词
        base = self.rag_prompt if rag_mode else self.base_prompt
        parts = [base]

        # 注入 Skills 元数据
        if self.skill_loader:
            skills_prompt = self.skill_loader.build_system_prompt("")
            if skills_prompt:
                parts.append(skills_prompt)

        # 注入记忆摘要
        if memory_summary:
            parts.append(f"\n## 用户信息\n{memory_summary}")

        return "\n".join(parts)

    def build_with_memory(self, memory_summary: str) -> str:
        """构建包含记忆的系统提示词.

        Args:
            memory_summary: 记忆摘要

        Returns:
            包含记忆的系统提示词
        """
        return self.build(memory_summary=memory_summary)

    def build_rag_with_memory(self, memory_summary: str) -> str:
        """构建包含记忆的 RAG 系统提示词.

        Args:
            memory_summary: 记忆摘要

        Returns:
            包含记忆的 RAG 系统提示词
        """
        return self.build(memory_summary=memory_summary, rag_mode=True)
