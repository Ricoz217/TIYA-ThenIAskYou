from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from TIYA.agent_tools.goal.tools.agent_goal import (
    CLOSED_GOAL_STATUSES,
    Goal,
    GoalNotFoundError,
    GoalStatus,
    GoalStep,
    GoalSummary,
    GoalTaskLink,
)


AGENT_DATABASE_NAME = "agent.sqlite3"
_APPLICATION_ID = 0x54494147
_SCHEMA_VERSION = 4

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS agent_events (
        sequence INTEGER PRIMARY KEY,
        id TEXT NOT NULL UNIQUE,
        payload TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS agent_tasks (
        queue TEXT NOT NULL,
        id TEXT NOT NULL,
        position INTEGER NOT NULL,
        payload TEXT NOT NULL,
        PRIMARY KEY (queue, id)
    )""",
    """CREATE TABLE IF NOT EXISTS context_windows (
        slot TEXT PRIMARY KEY,
        position INTEGER NOT NULL,
        header TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS context_items (
        slot TEXT NOT NULL REFERENCES context_windows(slot) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        id TEXT NOT NULL,
        position INTEGER NOT NULL,
        payload TEXT NOT NULL,
        PRIMARY KEY (slot, kind, id)
    )""",
    """CREATE TABLE IF NOT EXISTS scheduled_tasks (
        id TEXT PRIMARY KEY,
        task TEXT NOT NULL,
        job TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS agent_checkpoints (
        sequence INTEGER PRIMARY KEY,
        id TEXT NOT NULL UNIQUE,
        created_at REAL NOT NULL,
        snapshot BLOB NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS agent_checkpoint_order
        ON agent_checkpoints (created_at DESC, sequence DESC)""",
)

_GOAL_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS goals (
        sequence INTEGER PRIMARY KEY,
        id TEXT NOT NULL UNIQUE,
        target TEXT NOT NULL,
        status TEXT NOT NULL,
        steps TEXT NOT NULL,
        result TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS goal_tasks (
        sequence INTEGER PRIMARY KEY,
        task_id TEXT NOT NULL UNIQUE,
        goal_id TEXT NOT NULL REFERENCES goals(id),
        step_id TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS goal_task_order ON goal_tasks (goal_id, sequence)",
)

_GOAL_ACTIVITY_SCHEMA = """CREATE TABLE IF NOT EXISTS goal_activity (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    goal_id TEXT NOT NULL REFERENCES goals(id)
)"""

_EXPIRED_CHECKPOINTS = """
    SELECT id FROM agent_checkpoints
    WHERE created_at < ?
      AND id NOT IN (
        SELECT id FROM agent_checkpoints
        ORDER BY created_at DESC, sequence DESC LIMIT ?
      )
"""


class AgentStoreFormatError(ValueError):
    """数据库标记或版本不属于当前 AgentStore。"""


@dataclass(slots=True)
class AgentSnapshot:
    """现有 Agent 序列化格式。context_history=None 表示保留已保存的历史窗口。"""

    tasks: dict[str, dict[str, dict]]
    events: list[dict]
    context: dict | None
    context_history: dict[str, dict] | None = None


class ScheduledTaskRecord(TypedDict):
    task: dict
    job: dict


def _encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class AgentStore:
    """每个 Agent 的 SQLite 存储。同步方法由调用方安排到磁盘工作线程。"""

    def __init__(self, data_path: Path):
        self.path = data_path / AGENT_DATABASE_NAME
        self._init_lock = threading.Lock()

    @contextmanager
    def _connection(self, mode: str = "rwc") -> Iterator[sqlite3.Connection]:
        if mode == "rwc":
            self.path.parent.mkdir(parents=True, exist_ok=True)

        uri = f"{self.path.resolve().as_uri()}?mode={mode}"
        with closing(sqlite3.connect(uri, uri=True, timeout=3)) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            if mode == "rwc":
                self._initialize(connection)

            application_id = connection.execute("PRAGMA application_id").fetchone()[0]
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            # 清理可处理尚未启用 Goal 的库，运行时打开时会建立新增表。
            if application_id != _APPLICATION_ID or not 1 <= version <= _SCHEMA_VERSION:
                raise AgentStoreFormatError(f"无法识别 Agent 数据库格式: {self.path}")

            yield connection

    def _initialize(self, connection: sqlite3.Connection) -> None:
        with self._init_lock:
            application_id = connection.execute("PRAGMA application_id").fetchone()[0]
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if application_id not in (0, _APPLICATION_ID) or version == _SCHEMA_VERSION:
                return

            with connection:
                connection.execute("BEGIN IMMEDIATE")
                application_id = connection.execute("PRAGMA application_id").fetchone()[0]
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if application_id == 0:
                    if version != 0 or connection.execute(
                            "SELECT 1 FROM sqlite_master LIMIT 1"
                    ).fetchone():
                        raise AgentStoreFormatError(f"拒绝覆盖现有数据库: {self.path}")

                    for statement in _SCHEMA:
                        connection.execute(statement)

                    connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")

                elif application_id != _APPLICATION_ID or not 1 <= version < _SCHEMA_VERSION:
                    return

                if version == 2:
                    connection.execute("ALTER TABLE goals ADD COLUMN result TEXT")

                else:
                    for statement in _GOAL_SCHEMA:
                        connection.execute(statement)

                connection.execute(_GOAL_ACTIVITY_SCHEMA)
                if version > 0:
                    connection.execute("""
                        INSERT INTO goal_activity(slot, goal_id)
                        SELECT 1, goals.id
                        FROM agent_events JOIN goals ON goals.id = json_extract(payload, '$.event_id')
                        WHERE json_extract(payload, '$.event_type') = 'GOAL'
                          AND json_extract(payload, '$.event_data.action') = 'STEP_START'
                        ORDER BY agent_events.sequence DESC LIMIT 1
                    """)

                connection.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")

    def load_state(self) -> AgentSnapshot:
        """一次读事务恢复任务、事件、Context 和窗口顺序。新库返回空状态。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN")
            tasks: dict[str, dict[str, dict]] = {"pending": {}, "accomplished": {}}
            for queue, task_id, payload in connection.execute(
                    "SELECT queue, id, payload FROM agent_tasks ORDER BY queue, position"
            ):
                tasks[queue][task_id] = json.loads(payload)

            events = [
                json.loads(payload)
                for (payload,) in connection.execute(
                    "SELECT payload FROM agent_events ORDER BY sequence"
                )
            ]
            current = None
            history = {}
            for slot, header in connection.execute(
                    "SELECT slot, header FROM context_windows ORDER BY position"
            ):
                window = json.loads(header)
                window["messages"] = {}
                window["round"] = {}
                for kind, item_id, payload in connection.execute(
                        "SELECT kind, id, payload FROM context_items "
                        "WHERE slot=? ORDER BY kind, position",
                        (slot,),
                ):
                    key = "messages" if kind == "message" else "round"
                    window[key][item_id] = json.loads(payload)

                if slot:
                    history[slot] = window

                else:
                    current = window

            return AgentSnapshot(tasks, events, current, history)

    def save_state(self, snapshot: AgentSnapshot, *, replace_events: bool = False) -> None:
        """同一事务保存任务、事件和窗口。普通保存只向事件表写入新增记录。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if replace_events:
                connection.execute("DELETE FROM agent_events")

            self._save_events(connection, snapshot.events)
            self._save_tasks(connection, snapshot.tasks)
            if snapshot.context is not None:
                self._save_window(connection, "", 0, snapshot.context)

            if snapshot.context_history is not None:
                for position, (slot, window) in enumerate(snapshot.context_history.items()):
                    self._save_window(connection, slot, position, window)

                connection.execute(
                    "DELETE FROM context_windows WHERE slot<>'' "
                    "AND slot NOT IN (SELECT value FROM json_each(?))",
                    (_encode(list(snapshot.context_history)),),
                )

    @staticmethod
    def _save_events(connection: sqlite3.Connection, events: list[dict]) -> None:
        stored = {event_id for (event_id,) in connection.execute("SELECT id FROM agent_events")}
        incoming = {event["id"] for event in events}
        connection.executemany(
            "INSERT INTO agent_events (id, payload) VALUES (?, ?)",
            ((event["id"], _encode(event)) for event in events if event["id"] not in stored),
        )
        connection.executemany(
            "DELETE FROM agent_events WHERE id=?",
            ((event_id,) for event_id in stored - incoming),
        )

    @staticmethod
    def _save_tasks(connection: sqlite3.Connection, tasks: dict[str, dict[str, dict]]) -> None:
        stored = set(connection.execute("SELECT queue, id FROM agent_tasks"))
        incoming = set()
        for queue, records in tasks.items():
            incoming.update((queue, task_id) for task_id in records)
            connection.executemany(
                """INSERT INTO agent_tasks (queue, id, position, payload) VALUES (?, ?, ?, ?)
                ON CONFLICT(queue, id) DO UPDATE SET
                    position=excluded.position, payload=excluded.payload
                WHERE agent_tasks.position<>excluded.position
                   OR agent_tasks.payload<>excluded.payload""",
                ((queue, task_id, index, _encode(task))
                 for index, (task_id, task) in enumerate(records.items())),
            )

        connection.executemany("DELETE FROM agent_tasks WHERE queue=? AND id=?", stored - incoming)

    @staticmethod
    def _save_window(
            connection: sqlite3.Connection,
            slot: str,
            position: int,
            window: dict,
    ) -> None:
        header = {key: value for key, value in window.items() if key not in {"messages", "round"}}
        connection.execute(
            """INSERT INTO context_windows (slot, position, header) VALUES (?, ?, ?)
            ON CONFLICT(slot) DO UPDATE SET position=excluded.position, header=excluded.header
            WHERE context_windows.position<>excluded.position OR context_windows.header<>excluded.header""",
            (slot, position, _encode(header)),
        )
        for kind, items in (("message", window["messages"]), ("round", window["round"])):
            connection.executemany(
                """INSERT INTO context_items (slot, kind, id, position, payload)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(slot, kind, id) DO UPDATE SET
                    position=excluded.position, payload=excluded.payload
                WHERE context_items.position<>excluded.position
                   OR context_items.payload<>excluded.payload""",
                ((slot, kind, item_id, index, _encode(payload))
                 for index, (item_id, payload) in enumerate(items.items())),
            )
            connection.execute(
                "DELETE FROM context_items WHERE slot=? AND kind=? "
                "AND id NOT IN (SELECT value FROM json_each(?))",
                (slot, kind, _encode(list(items))),
            )

    def load_schedules(self) -> dict[str, ScheduledTaskRecord]:
        with self._connection() as connection:
            return {
                key: {"task": json.loads(task), "job": json.loads(job)}
                for key, task, job in connection.execute("SELECT id, task, job FROM scheduled_tasks")
            }

    def save_schedules(self, schedules: dict[str, ScheduledTaskRecord]) -> None:
        """将每个定时任务的业务定义和对应 APScheduler job 成对提交。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                """INSERT INTO scheduled_tasks (id, task, job) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET task=excluded.task, job=excluded.job
                WHERE scheduled_tasks.task<>excluded.task OR scheduled_tasks.job<>excluded.job""",
                ((key, _encode(record["task"]), _encode(record["job"]))
                 for key, record in schedules.items()),
            )
            connection.execute(
                "DELETE FROM scheduled_tasks WHERE id NOT IN (SELECT value FROM json_each(?))",
                (_encode(list(schedules)),),
            )

    def insert_goal(self, goal: Goal) -> None:
        with self._connection() as connection, connection:
            connection.execute(
                "INSERT INTO goals(id, target, status, steps, result) VALUES (?, ?, ?, ?, ?)",
                (goal.goal_id, goal.target, goal.status, _encode([asdict(step) for step in goal.steps]), goal.result),
            )

    def list_goals(
            self,
            tail: int | None = None,
            *,
            active_only: bool = False,
    ) -> list[GoalSummary]:
        """从匹配状态的目标中取最后 tail 条，按创建顺序返回。None 读取全部。"""
        if tail is not None and tail < 0:
            raise ValueError("tail 不能小于 0")

        limit = -1 if tail is None else min(tail, 2**63 - 1)
        where = "WHERE status IN (?, ?) " if active_only else ""
        params = (GoalStatus.ACTIVE, GoalStatus.WAITING, limit) if active_only else (limit,)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, target, status, json_extract(steps, '$[#-1].working_on'), result "
                f"FROM goals {where}ORDER BY sequence DESC LIMIT ?",
                params,
            ).fetchall()

        return [
            GoalSummary(goal_id, target, GoalStatus(status), working_on, result)
            for goal_id, target, status, working_on, result in reversed(rows)
        ]

    def latest_moved_goal(self) -> GoalSummary | None:
        with self._connection() as connection:
            row = connection.execute("""
                SELECT goals.id, target, status, json_extract(steps, '$[#-1].working_on'), result
                FROM goal_activity JOIN goals ON goals.id = goal_activity.goal_id
            """).fetchone()

        if row is None:
            return None

        goal_id, target, status, working_on, result = row
        return GoalSummary(goal_id, target, GoalStatus(status), working_on, result)

    def get_goal(self, goal_id: str) -> Goal:
        with self._connection() as connection, connection:
            connection.execute("BEGIN")
            return self._read_goal(connection, goal_id)

    def get_goal_for_step(self, step_id: str) -> Goal:
        """在同一读事务内定位步骤所属目标并读取其任务关联。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN")
            row = connection.execute(
                """SELECT goals.id FROM goals, json_each(goals.steps) AS step
                   WHERE json_extract(step.value, '$.id') = ?""",
                (step_id,),
            ).fetchone()
            if row is None:
                raise GoalNotFoundError(f"步骤 [{step_id}] 不存在")

            return self._read_goal(connection, row[0])

    @staticmethod
    def _read_goal(connection: sqlite3.Connection, goal_id: str) -> Goal:
        row = connection.execute(
            "SELECT target, status, steps, result FROM goals WHERE id=?", (goal_id,)
        ).fetchone()
        if row is None:
            raise GoalNotFoundError(f"Goal [{goal_id}] 不存在")

        target, status, encoded_steps, result = row
        return Goal(
            goal_id=goal_id,
            target=target,
            status=GoalStatus(status),
            steps=[GoalStep(**step) for step in json.loads(encoded_steps)],
            result=result,
            tasks=[
                GoalTaskLink(task_id=task_id, step_id=step_id)
                for task_id, step_id in connection.execute(
                    "SELECT task_id, step_id FROM goal_tasks WHERE goal_id=? ORDER BY sequence",
                    (goal_id,),
                )
            ],
        )

    def update_goal(
            self,
            goal_id: str,
            update: Callable[[Goal], None],
            *,
            mark_move_on: bool = False,
    ) -> Goal:
        """串行读取和更新目标。update 修改当前记录，无需自行提交。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            goal = self._read_goal(connection, goal_id)
            update(goal)
            connection.execute(
                "UPDATE goals SET status=?, steps=?, result=? WHERE id=?",
                (goal.status, _encode([asdict(step) for step in goal.steps]), goal.result, goal.goal_id),
            )
            if mark_move_on:
                connection.execute(
                    "INSERT OR REPLACE INTO goal_activity(slot, goal_id) VALUES (1, ?)",
                    (goal_id,),
                )

            return goal

    def bind_goal_task(
            self,
            goal_id: str,
            task_id: str,
            task: dict | None,
            *,
            allow_unbound: bool = False,
    ) -> bool:
        """写入当前步骤归属。可恢复的任务同时写入待执行表，运行时任务只保存归属。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            goal = connection.execute(
                """SELECT status,
                    CASE WHEN json_type(steps, '$[#-1].result')='null'
                    THEN json_extract(steps, '$[#-1].id') END
                FROM goals WHERE id=?""",
                (goal_id,),
            ).fetchone()
            if goal is None:
                if allow_unbound:
                    return False

                raise GoalNotFoundError(f"Goal [{goal_id}] 不存在")

            status, step_id = goal
            if GoalStatus(status) in CLOSED_GOAL_STATUSES:
                if allow_unbound:
                    return False

                raise ValueError(f"Goal [{goal_id}] 已结束，请先重开")

            connection.execute(
                "INSERT INTO goal_tasks (task_id, goal_id, step_id) VALUES (?, ?, ?)",
                (task_id, goal_id, step_id),
            )
            if task is not None:
                connection.execute(
                    """INSERT INTO agent_tasks (queue, id, position, payload)
                    VALUES ('pending', ?, (
                        SELECT coalesce(max(position) + 1, 0) FROM agent_tasks WHERE queue='pending'
                    ), ?)""",
                    (task_id, _encode(task)),
                )

            return True

    def save_checkpoint(self, snapshot: AgentSnapshot, created_at: float) -> str:
        """保存可独立读取的检查点。created_at 是 Unix 秒数。"""
        checkpoint_id = uuid4().hex
        payload = {
            "tasks": snapshot.tasks,
            "events": snapshot.events,
            "context": snapshot.context,
            "context_history": snapshot.context_history,
        }
        packed = zlib.compress(_encode(payload).encode("utf-8"), level=1)
        with self._connection() as connection, connection:
            connection.execute(
                "INSERT INTO agent_checkpoints (id, created_at, snapshot) VALUES (?, ?, ?)",
                (checkpoint_id, created_at, packed),
            )

        return checkpoint_id

    def latest_checkpoint(self) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id FROM agent_checkpoints ORDER BY created_at DESC, sequence DESC LIMIT 1"
            ).fetchone()

        return row[0] if row is not None else None

    def load_checkpoint(self, checkpoint_id: str) -> AgentSnapshot | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT snapshot FROM agent_checkpoints WHERE id=?", (checkpoint_id,)
            ).fetchone()

        if row is None:
            return None

        return AgentSnapshot(**json.loads(zlib.decompress(row[0])))

    def scan_checkpoints(self, cutoff: float, keep_latest: int) -> tuple[str, ...]:
        """只读扫描已有 Agent 库。cutoff 使用 Unix 秒数。"""
        with self._connection("ro") as connection:
            return tuple(
                checkpoint_id
                for (checkpoint_id,) in connection.execute(
                    _EXPIRED_CHECKPOINTS, (cutoff, keep_latest)
                )
            )

    def delete_checkpoints(
            self,
            candidates: tuple[str, ...],
            cutoff: float,
            keep_latest: int,
    ) -> int:
        """在写事务内重新核对保留规则，只删除确认计划里的检查点。"""
        with self._connection("rw") as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            deleted = connection.execute(
                f"""DELETE FROM agent_checkpoints
                WHERE id IN (SELECT value FROM json_each(?))
                  AND id IN ({_EXPIRED_CHECKPOINTS})""",
                (_encode(candidates), cutoff, keep_latest),
            )
            return deleted.rowcount
