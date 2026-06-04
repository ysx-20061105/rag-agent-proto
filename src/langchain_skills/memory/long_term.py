"""长期记忆管理模块.

基于SQLite的持久化记忆实现。
"""

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from .config import LongTermConfig, get_config
from .models import Memory, MemoryType, SessionMetadata

logger = logging.getLogger(__name__)


class LongTermMemory:
    """长期记忆管理.

    使用SQLite存储持久化记忆。
    """

    def __init__(self, config: Optional[LongTermConfig] = None):
        """初始化长期记忆管理器.

        Args:
            config: 长期记忆配置，如未提供则使用全局配置.
        """
        self.config = config or get_config().long_term
        self._init_db()

    def _init_db(self) -> None:
        """初始化SQLite数据库."""
        db_path = Path(self.config.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # check_same_thread=False 允许多线程使用同一连接
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """创建数据库表."""
        cursor = self._conn.cursor()

        # 记忆表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT,
                importance_score REAL DEFAULT 0.5,
                access_count INTEGER DEFAULT 0,
                last_accessed_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP,
                metadata JSON
            )
        """)

        # 会话表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT,
                started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                ended_at TIMESTAMP,
                message_count INTEGER DEFAULT 0,
                summary TEXT,
                metadata JSON
            )
        """)

        # 创建索引
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_session 
            ON memories(session_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_type 
            ON memories(memory_type)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_importance 
            ON memories(importance_score)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_created 
            ON memories(created_at)
        """)

        self._conn.commit()

    def save_memory(self, memory: Memory) -> None:
        """保存记忆到数据库.

        Args:
            memory: 要保存的记忆对象
        """
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO memories 
            (id, session_id, memory_type, content, summary, importance_score, 
             access_count, last_accessed_at, created_at, expires_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                memory.id,
                memory.session_id,
                memory.memory_type.value,
                memory.content,
                memory.summary,
                memory.importance_score,
                memory.access_count,
                memory.last_accessed_at.isoformat() if memory.last_accessed_at else None,
                memory.created_at.isoformat(),
                memory.expires_at.isoformat() if memory.expires_at else None,
                json.dumps(memory.metadata),
            ),
        )
        self._conn.commit()
        logger.debug(f"已保存记忆: {memory.id}")

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """获取单条记忆.

        Args:
            memory_id: 记忆ID

        Returns:
            记忆对象，如果不存在则返回None
        """
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
        row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_memory(row)

    def search_memories(
        self,
        query: str,
        memory_type: Optional[MemoryType] = None,
        limit: int = 10,
    ) -> List[Memory]:
        """搜索记忆.

        Args:
            query: 搜索关键词
            memory_type: 记忆类型过滤
            limit: 返回结果数量限制

        Returns:
            匹配的记忆列表
        """
        cursor = self._conn.cursor()

        # 构建查询
        sql = "SELECT * FROM memories WHERE content LIKE ?"
        params: list = [f"%{query}%"]

        if memory_type is not None:
            sql += " AND memory_type = ?"
            params.append(memory_type.value)

        sql += " ORDER BY importance_score DESC, created_at DESC LIMIT ?"
        params.append(limit)

        cursor.execute(sql, params)
        rows = cursor.fetchall()

        return [self._row_to_memory(row) for row in rows]

    def get_session_memories(self, session_id: str) -> List[Memory]:
        """获取会话的所有记忆.

        Args:
            session_id: 会话ID

        Returns:
            该会话的记忆列表
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM memories WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        )
        rows = cursor.fetchall()

        return [self._row_to_memory(row) for row in rows]

    def update_access(self, memory_id: str) -> None:
        """更新记忆访问信息.

        Args:
            memory_id: 记忆ID
        """
        cursor = self._conn.cursor()
        cursor.execute(
            """
            UPDATE memories 
            SET access_count = access_count + 1, last_accessed_at = ?
            WHERE id = ?
        """,
            (datetime.now().isoformat(), memory_id),
        )
        self._conn.commit()

    def delete_memory(self, memory_id: str) -> None:
        """删除记忆.

        Args:
            memory_id: 记忆ID
        """
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        logger.debug(f"已删除记忆: {memory_id}")

    def cleanup_expired(self) -> int:
        """清理过期记忆.

        Returns:
            清理的记忆数量
        """
        cursor = self._conn.cursor()
        now = datetime.now().isoformat()

        cursor.execute(
            """
            DELETE FROM memories 
            WHERE expires_at IS NOT NULL AND expires_at < ?
        """,
            (now,),
        )

        deleted_count = cursor.rowcount
        self._conn.commit()

        if deleted_count > 0:
            logger.info(f"已清理 {deleted_count} 条过期记忆")

        return deleted_count

    def get_memories_by_importance(
        self, min_importance: float = 0.0, limit: int = 100
    ) -> List[Memory]:
        """按重要性获取记忆.

        Args:
            min_importance: 最低重要性阈值
            limit: 返回结果数量限制

        Returns:
            记忆列表
        """
        cursor = self._conn.cursor()
        cursor.execute(
            """
            SELECT * FROM memories 
            WHERE importance_score >= ? 
            ORDER BY importance_score DESC 
            LIMIT ?
        """,
            (min_importance, limit),
        )
        rows = cursor.fetchall()

        return [self._row_to_memory(row) for row in rows]

    def get_memory_count(self) -> int:
        """获取记忆总数.

        Returns:
            记忆数量
        """
        cursor = self._conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM memories")
        return cursor.fetchone()[0]

    def save_session(self, session: SessionMetadata) -> None:
        """保存会话元数据.

        Args:
            session: 会话元数据
        """
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO sessions 
            (session_id, user_id, started_at, ended_at, message_count, summary, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session.session_id,
                session.user_id,
                session.started_at.isoformat(),
                session.ended_at.isoformat() if session.ended_at else None,
                session.message_count,
                session.summary,
                json.dumps(session.metadata),
            ),
        )
        self._conn.commit()

    def get_session(self, session_id: str) -> Optional[SessionMetadata]:
        """获取会话元数据.

        Args:
            session_id: 会话ID

        Returns:
            会话元数据，如果不存在则返回None
        """
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        row = cursor.fetchone()

        if row is None:
            return None

        return SessionMetadata(
            session_id=row["session_id"],
            user_id=row["user_id"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
            message_count=row["message_count"],
            summary=row["summary"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        """将数据库行转换为Memory对象.

        Args:
            row: 数据库行

        Returns:
            Memory对象
        """
        return Memory(
            id=row["id"],
            session_id=row["session_id"],
            memory_type=MemoryType(row["memory_type"]),
            content=row["content"],
            summary=row["summary"],
            importance_score=row["importance_score"],
            access_count=row["access_count"],
            last_accessed_at=(
                datetime.fromisoformat(row["last_accessed_at"])
                if row["last_accessed_at"]
                else None
            ),
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=(
                datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None
            ),
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    def close(self) -> None:
        """关闭数据库连接."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        """上下文管理器入口."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口."""
        self.close()
        return False
