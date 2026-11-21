import asyncio
import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from TIYA.LLM_connect import Context, TextPrompt
import TIYA.agent.agent_structure as agent_structure
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_scheduler import AsyncSchedulerManager
from TIYA.agent.agent_structure import (
    AgentContext,
    AgentHistory,
    AgentHistoryManager,
    AgentTask,
    TaskStatus,
    AgentTaskQueue,
    AgentScheTask,
    AgentScheTaskManage,
    Trigger,
    HistoryType,
)


class _Logger:
    def __init__(self):
        self.errors: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def debug(self, _message: str) -> None:
        pass

    def warning(self, _message: str) -> None:
        pass


class _SerializedTask:
    def __init__(
            self,
            value: str,
            started: threading.Event | None = None,
            resume: threading.Event | None = None,
    ) -> None:
        self.value = value
        self.started = started
        self.resume = resume

    def to_dict(self) -> dict[str, str]:
        if self.started is not None:
            self.started.set()
        if self.resume is not None and not self.resume.wait(timeout=1):
            raise TimeoutError("task serialization did not resume")
        return {"value": self.value}


def _context(text: str) -> Context:
    return Context(TextPrompt(role="user", text=text))


def _bare_agent(tmp_path) -> BaseAgent:
    agent = object.__new__(BaseAgent)
    agent._history = AgentHistoryManager(max_history=10)
    agent._context = AgentContext(max_history=10)
    agent._store = AgentStore(tmp_path)
    agent._task_queue = AgentTaskQueue(max_accomplished_task=10)
    agent._scheduler = type("Scheduler", (), {"save_task": lambda self: None})()
    agent._functions = {}
    agent._logger = _Logger()
    agent._log_prefix = lambda: "Agent test"
    return agent


def test_agent_history_serializes_event_id() -> None:
    history = AgentHistory(
        event_type=HistoryType.USER_ASK,
        event_data={"text": "hello"},
        event_id="event-123",
    )

    assert history.to_dict()["event_id"] == "event-123"


def test_agent_sqlite_round_trip_preserves_context_and_events(tmp_path) -> None:
    agent = _bare_agent(tmp_path)
    agent._context.current_window = _context("current")
    agent._context.window_history = {"old": _context("history")}
    agent._history.user_ask({"text": "hello"})

    agent.save_agent(save_context_history=True)
    agent._context.current_window.append(TextPrompt("assistant", "new"))
    agent.save_agent()

    loaded = _bare_agent(tmp_path)
    asyncio.run(loaded._load_state())

    assert loaded._context.to_dict() == agent._context.to_dict()
    assert list(loaded._history.history) == list(agent._history.history)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["agent.sqlite3"]
    assert not loaded._logger.errors


def test_agent_restores_pending_and_completed_tasks(tmp_path) -> None:
    agent = _bare_agent(tmp_path)
    pending = AgentTask(function={"example": len}, input_params={"obj": "abc"}, status=TaskStatus.RUNNING)
    complete = AgentTask(function={"example": len}, results={"result": 3}, status=TaskStatus.DONE)
    agent._task_queue.tasks[pending.id] = pending
    agent._task_queue.accomplished_task[complete.id] = complete
    agent.save_agent()

    loaded = _bare_agent(tmp_path)
    loaded._functions["example"] = len
    asyncio.run(loaded._load_state())

    assert loaded._task_queue.tasks[pending.id].status is TaskStatus.READY
    assert loaded._task_queue.tasks[pending.id].function == {"example": len}
    assert loaded._task_queue.accomplished_task[complete.id].results == {"result": 3}


def test_normal_save_skips_checkpoints_and_legacy_json(tmp_path) -> None:
    legacy = tmp_path / "agent_history.json"
    legacy.write_text('{"data":[{"id":"legacy"}]}', encoding="utf-8")
    agent = _bare_agent(tmp_path)

    asyncio.run(agent._load_state())
    agent.save_agent()
    assert not agent._history.history
    assert agent._store.latest_checkpoint() is None
    assert legacy.read_text(encoding="utf-8") == '{"data":[{"id":"legacy"}]}'


def test_failed_save_rolls_back_all_tables(tmp_path) -> None:
    agent = _bare_agent(tmp_path)
    agent._history.user_ask({"text": "saved"})
    agent._context.current_window = _context("saved")
    agent.save_agent()

    old = agent._store.load_state()
    pending = AgentSnapshot(
        tasks={"pending": {"broken": {"value": object()}}, "accomplished": {}},
        events=[AgentHistory(HistoryType.USER_ASK, {"text": "unsaved"}).to_dict()],
        context=_context("unsaved").to_dict(),
    )
    with pytest.raises(TypeError):
        agent._store.save_state(pending)

    assert agent._store.load_state() == old


def test_unchanged_events_and_context_messages_are_not_rewritten(tmp_path) -> None:
    agent = _bare_agent(tmp_path)
    agent._context.current_window = _context("first")
    agent._history.user_ask({"text": "first"})
    agent.save_agent()
    database = tmp_path / "agent.sqlite3"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.executescript("""
            CREATE TRIGGER keep_events BEFORE UPDATE ON agent_events
            BEGIN SELECT RAISE(ABORT, 'event rewritten'); END;
            CREATE TRIGGER keep_messages BEFORE UPDATE ON context_items
            WHEN OLD.kind = 'message'
            BEGIN SELECT RAISE(ABORT, 'message rewritten'); END;
        """)

    agent._context.current_window.append(TextPrompt("assistant", "second"))
    agent._history.llm_response({"text": "second"})
    agent.save_agent()

    assert not agent._logger.errors
    assert len(agent._store.load_state().events) == 2
    assert len(agent._store.load_state().context["messages"]) == 2


def test_checkpoint_keeps_its_own_history_and_context(tmp_path) -> None:
    agent = _bare_agent(tmp_path)
    agent._history.user_ask({"text": "old"})
    agent._context.current_window = _context("old")
    asyncio.run(_save_checkpoint(agent))
    checkpoint = agent._store.latest_checkpoint()

    agent._history.history.clear()
    agent._context.current_window = _context("new")
    agent.save_agent(save_context_history=True)

    snapshot = agent._store.load_checkpoint(checkpoint)
    assert [message["data"]["text"] for message in snapshot.context["messages"].values()] == ["old"]
    assert snapshot.events[0]["event_data"] == {"text": "old"}


async def _save_checkpoint(agent) -> None:
    agent._persistence_lock = asyncio.Lock()
    await agent._save_checkpoint_async()


def test_scheduled_task_stays_paused_and_rebinds_after_restart(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        agent_structure, "SETTING_CFG", SimpleNamespace(Agent=SimpleNamespace(AgentWorkerTimeout=60))
    )

    async def run() -> None:
        tasks = AgentScheTaskManage()
        scheduler = AsyncSchedulerManager("first", tasks, AgentStore(tmp_path), "UTC")
        await scheduler.start({"example": len})
        task = AgentScheTask(
            function={"example": len},
            trigger_spec=Trigger(hour="12"),
        )
        scheduler.add_job(task)
        scheduler.pause_job(task)
        await scheduler.shutdown()

        restored_tasks = AgentScheTaskManage()
        restored = AsyncSchedulerManager("second", restored_tasks, AgentStore(tmp_path), "UTC")
        await restored.start({"example": len})
        try:
            job = restored.check_job(task.id)
            assert job is not None
            assert job.next_run_time is None
            assert tuple(job.args) == (task.id, "second")
            assert restored_tasks.tasks[task.id].function == {"example": len}
            assert restored_tasks.tasks[task.id].paused

        finally:
            await restored.shutdown()

    asyncio.run(run())


def test_schedule_status_refresh_removes_orphan_without_writing_sqlite(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        agent_structure, "SETTING_CFG", SimpleNamespace(Agent=SimpleNamespace(AgentWorkerTimeout=60))
    )

    async def run() -> None:
        agent = _bare_agent(tmp_path)
        tasks = AgentScheTaskManage()
        scheduler = AsyncSchedulerManager("test", tasks, agent._store, "UTC")
        agent._schedule_tasks = tasks
        agent._scheduler = scheduler
        agent._persistence_lock = asyncio.Lock()
        await scheduler.start({"example": len})
        try:
            task = AgentScheTask(function={"example": len}, trigger_spec=Trigger(hour="12"))
            scheduler.add_job(task)
            tasks.remove(task)
            with monkeypatch.context() as patch:
                def fail_on_write(_records) -> None:
                    pytest.fail("异步状态刷新期间发生同步 SQLite 写入")

                patch.setattr(agent._store, "save_schedules", fail_on_write)
                agent._update_scheduled_tasks()

            assert scheduler.check_job(task.id) is None
            await agent.save_agent_async()
            assert not agent._store.load_schedules()

        finally:
            await scheduler.shutdown()

    asyncio.run(run())


def test_async_saves_use_agent_executor_and_serialize_per_agent(tmp_path) -> None:
    async def run_test() -> None:
        agent = _bare_agent(tmp_path)
        agent._persistence_lock = asyncio.Lock()
        event_loop_thread = threading.get_ident()
        worker_threads: list[int] = []
        active = 0
        max_active = 0
        state_lock = threading.Lock()

        def save_snapshot(_snapshot: AgentSnapshot) -> None:
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            worker_threads.append(threading.get_ident())
            time.sleep(0.02)
            with state_lock:
                active -= 1

        agent._save_snapshot = save_snapshot
        await asyncio.gather(
            BaseAgent.save_agent_async(agent),
            BaseAgent.save_agent_async(agent, save_context_history=True),
        )

        assert worker_threads
        assert all(thread_id != event_loop_thread for thread_id in worker_threads)
        assert max_active == 1

    asyncio.run(run_test())


def test_cancelled_save_keeps_the_next_save_ordered(tmp_path) -> None:
    async def run() -> None:
        agent = _bare_agent(tmp_path)
        agent._persistence_lock = asyncio.Lock()
        first_started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        finished = threading.Event()
        observations = []

        def save(snapshot: AgentSnapshot) -> None:
            if not snapshot.events:
                loop.call_soon_threadsafe(first_started.set)
                release.wait(2)
                finished.set()
            else:
                observations.append(finished.is_set())

        agent._save_snapshot = save
        first = asyncio.create_task(agent.save_agent_async())
        await first_started.wait()
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        agent._history.user_ask({"text": "new"})
        second = asyncio.create_task(agent.save_agent_async())
        try:
            await asyncio.sleep(0.02)
        finally:
            release.set()

        with pytest.raises(asyncio.CancelledError):
            await first
        await second
        assert observations == [True]

    asyncio.run(run())


def test_task_queue_serialization_copies_pending_tasks_before_iteration() -> None:
    queue = AgentTaskQueue(max_accomplished_task=10)
    started = threading.Event()
    resume = threading.Event()
    queue.tasks["first"] = _SerializedTask("first", started, resume)
    queue.tasks["second"] = _SerializedTask("second")

    def mutate() -> None:
        if started.wait(timeout=1):
            queue.tasks["late"] = _SerializedTask("late")
        resume.set()

    mutation = threading.Thread(target=mutate)
    mutation.start()
    try:
        snapshot = queue.to_dict()
    finally:
        resume.set()
        mutation.join(timeout=1)

    assert set(snapshot["pending"]) == {"first", "second"}


def test_task_queue_serialization_copies_accomplished_tasks_before_iteration() -> None:
    queue = AgentTaskQueue(max_accomplished_task=10)
    started = threading.Event()
    resume = threading.Event()
    queue.accomplished_task["first"] = _SerializedTask("first", started, resume)
    queue.accomplished_task["second"] = _SerializedTask("second")

    def mutate() -> None:
        if started.wait(timeout=1):
            queue.accomplished_task["late"] = _SerializedTask("late")
        resume.set()

    mutation = threading.Thread(target=mutate)
    mutation.start()
    try:
        snapshot = queue.to_dict()
    finally:
        resume.set()
        mutation.join(timeout=1)

    assert set(snapshot["accomplished"]) == {"first", "second"}


def test_list_tasks_status_limits_each_category_and_keeps_unread_entries(tmp_path) -> None:
    agent = _bare_agent(tmp_path)

    def tasks() -> dict:
        return {
            category: [{"task_id": f"{category}-{index}"} for index in range(12)]
            for category in ("schedule", "running", "accomplished")
        }

    agent.get_tasks_list = tasks
    agent._task_queue.show_tasks.update(task["task_id"] for task in tasks()["accomplished"])

    first = agent.list_tasks_status()
    assert first == {category: entries[-10:] for category, entries in tasks().items()}
    assert agent._task_queue.show_tasks == {"accomplished-0", "accomplished-1"}

    assert agent.list_tasks_status(tail=0) == {"schedule": [], "running": [], "accomplished": []}
    with pytest.raises(ValueError, match="tail"):
        agent.list_tasks_status(tail=-1)

    second = agent.list_tasks_status(tail=1)
    assert second["accomplished"] == [{"task_id": "accomplished-1"}]
    assert agent._task_queue.show_tasks == {"accomplished-0"}

    all_statuses = agent.list_tasks_status(list_all=True, tail=1)
    assert all_statuses["accomplished"] == [{"task_id": "accomplished-11"}]
    assert agent._task_queue.show_tasks == {"accomplished-0"}
