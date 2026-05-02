"""基于 H2 标题切分的 Markdown 文档分块器，支持重叠."""

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Optional

from .constants import OVERLAP_CHARS, DEFAULT_CHUNK_SIZE
from .models import Chunk, Document

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    """块的元数据."""

    h1_title: str = ""
    h2_title: str = ""
    h2_level: int = 2  # 默认 H2 级别
    section_path: str = ""  # 完整路径: H1 > H2


class MarkdownChunker:
    """基于 H2 标题将 Markdown 文档拆分为块."""

    def __init__(
        self,
        overlap_chars: int = OVERLAP_CHARS,
        max_chunk_size: int = DEFAULT_CHUNK_SIZE,
        min_chunk_size: int = 50,
    ):
        """初始化 Markdown 分块器.

        Args:
            overlap_chars: 块之间的重叠字符数.
            max_chunk_size: 最大块大小（字符数）.
            min_chunk_size: 最小块大小（字符数）.
        """
        self.overlap_chars = overlap_chars
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size

    def chunk_document(
        self,
        content: str,
        doc_id: str,
        file_path: str,
    ) -> list[Chunk]:
        """将 Markdown 文档拆分为块.

        Args:
            content: 完整的 Markdown 内容.
            doc_id: 文档 ID.
            file_path: 源文件路径.

        Returns:
            Chunk 对象列表.
        """
        # 解析标题
        headings = self._extract_headings(content)

        if not headings:
            # 没有标题，将整个内容作为一个块
            return [self._create_chunk(content, doc_id, "", "", 0, 0, len(content))]

        # 提取 H1 和 H2 节
        sections = self._extract_sections(content, headings)
        chunks = []

        for section in sections:
            section_content = section["content"].strip()

            if not section_content:
                continue

            # 如果节太大，进一步拆分
            if len(section_content) > self.max_chunk_size:
                sub_chunks = self._split_large_section(
                    section_content,
                    doc_id,
                    section["h1_title"],
                    section["h2_title"],
                    section["start"],
                    section["h2_index"],
                )
                chunks.extend(sub_chunks)
            else:
                chunk = self._create_chunk(
                    content=section_content,
                    doc_id=doc_id,
                    h2_title=section["h2_title"],
                    h1_title=section["h1_title"],
                    start=section["start"],
                    end=section["end"],
                    chunk_index=section["h2_index"],
                )
                chunks.append(chunk)

        # 如果没有创建块，从整个内容创建一个
        if not chunks:
            chunks = [
                self._create_chunk(
                    content=content.strip(),
                    doc_id=doc_id,
                    h2_title="",
                    h1_title=headings[0]["title"] if headings else "",
                    start=0,
                    end=len(content),
                    chunk_index=0,
                )
            ]

        return chunks

    def _extract_headings(self, content: str) -> list[dict]:
        """从 Markdown 中提取所有 H1 和 H2 标题.

        Args:
            content: Markdown 内容.

        Returns:
            包含标题、级别和位置的字典列表.
        """
        headings = []
        pattern = r"^(#{1,6})\s+(.+)$"

        for match in re.finditer(pattern, content, re.MULTILINE):
            level = len(match.group(1))
            title = match.group(2).strip()

            if level <= 2:  # 仅 H1 和 H2
                headings.append(
                    {
                        "title": title,
                        "level": level,
                        "start": match.start(),
                        "end": match.end(),
                    }
                )

        return headings

    def _extract_sections(
        self,
        content: str,
        headings: list[dict],
    ) -> list[dict]:
        """提取 H2 标题之间的节.

        Args:
            content: 完整的 Markdown 内容.
            headings: 标题列表.

        Returns:
            节字典列表.
        """
        sections = []

        # 仅筛选 H2 标题
        h2_headings = [h for h in headings if h["level"] == 2]

        if not h2_headings:
            # 没有 H2 标题，将整个内容作为一个节
            h1 = headings[0] if headings else {"title": "", "start": 0, "end": 0}
            return [
                {
                    "h1_title": h1["title"],
                    "h2_title": "",
                    "content": content,
                    "start": 0,
                    "end": len(content),
                    "h2_index": 0,
                }
            ]

        # 从第一个 H1 获取 H1 标题
        h1_title = ""
        for h in headings:
            if h["level"] == 1:
                h1_title = h["title"]
                break

        for i, h2 in enumerate(h2_headings):
            start = h2["end"]
            end = (
                h2_headings[i + 1]["start"]
                if i + 1 < len(h2_headings)
                else len(content)
            )

            section_content = content[start:end]

            sections.append(
                {
                    "h1_title": h1_title,
                    "h2_title": h2["title"],
                    "content": section_content,
                    "start": start,
                    "end": end,
                    "h2_index": i,
                }
            )

        return sections

    def _split_large_section(
        self,
        content: str,
        doc_id: str,
        h1_title: str,
        h2_title: str,
        base_offset: int,
        chunk_index: int,
    ) -> list[Chunk]:
        """将大节拆分为带有重叠的小块.

        Args:
            content: 节内容.
            doc_id: 文档 ID.
            h1_title: H1 标题.
            h2_title: H2 标题.
            base_offset: 文档中的基础字符偏移.
            chunk_index: 起始块索引.

        Returns:
            Chunk 对象列表.
        """
        chunks = []
        offset = 0

        while offset < len(content):
            end_offset = min(offset + self.max_chunk_size, len(content))

            # 尝试在段落或句子边界处断开
            if end_offset < len(content):
                break_point = self._find_break_point(content[offset:end_offset])
                if break_point > self.min_chunk_size:
                    end_offset = offset + break_point

            chunk_content = content[offset:end_offset]
            overlap = ""

            # 为后续块添加重叠
            if offset > 0 and self.overlap_chars > 0:
                overlap_start = max(0, offset - self.overlap_chars)
                overlap = content[overlap_start:offset]

            chunks.append(
                self._create_chunk(
                    content=chunk_content,
                    doc_id=doc_id,
                    h2_title=h2_title,
                    h1_title=h1_title,
                    start=base_offset + offset,
                    end=base_offset + end_offset,
                    chunk_index=chunk_index,
                    overlap_content=overlap if overlap else None,
                )
            )

            chunk_index += 1
            offset = end_offset - self.overlap_chars if self.overlap_chars > 0 else end_offset

            if offset <= chunks[-1].start_char:
                break

        return chunks

    def _find_break_point(self, text: str) -> int:
        """在文本中找到好的断点（段落或双换行）.

        Args:
            text: 要搜索的文本.

        Returns:
            断点的字符位置，未找到则返回 0.
        """
        # 尝试双换行（段落断开）
        double_newline = text.rfind("\n\n")
        if double_newline > self.min_chunk_size // 2:
            return double_newline + 2

        # 尝试单换行
        single_newline = text.rfind("\n")
        if single_newline > self.min_chunk_size // 2:
            return single_newline + 1

        # 尝试句子断开
        for punct in [". ", "! ", "? "]:
            pos = text.rfind(punct)
            if pos > self.min_chunk_size // 2:
                return pos + len(punct)

        return 0

    def _create_chunk(
        self,
        content: str,
        doc_id: str,
        h2_title: str,
        h1_title: str,
        start: int,
        end: int,
        chunk_index: int,
        overlap_content: Optional[str] = None,
    ) -> Chunk:
        """创建 Chunk 对象.

        Args:
            content: 块内容.
            doc_id: 文档 ID.
            h2_title: H2 标题.
            h1_title: H1 标题.
            start: 起始位置.
            end: 结束位置.
            chunk_index: 块索引.
            overlap_content: 前一个块的重叠内容.

        Returns:
            Chunk 对象.
        """
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_id=doc_id,
            h1_title=h1_title,
            h2_title=h2_title,
            chunk_index=chunk_index,
            content=content,
            content_length=len(content),
            overlap_content=overlap_content,
            start_char=start,
            end_char=end,
        )
