import asyncio
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from TIYA.agent import agent as agent_module
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_goal import AgentGoalManager, GoalStatus
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_skill import SkillManager
from TIYA.agent.agent_structure import AgentHistoryManager, AgentTask, AgentTaskQueue
from TIYA.config import BASE_SKILL_DIR
from TIYA.llm.tool_schema import build_tool_payloads


def test_goal_records_are_append_only_and_survive_restart(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal = await manager.create_goal("排查上传失败")
        assert goal["working_on"] is None
        goal_id = goal["id"]
        started = await manager.move_on(goal_id, "查日志")
        next_step = await manager.move_on(goal_id, "验证修复", "发现权限配置错误")
        assert next_step["steps"][0] == {
            "id": started["steps"][0]["id"],
            "working_on": "查日志",
            "result": "发现权限配置错误",
        }
        await manager.set_goal_status(goal_id, "FAIL", "复测仍然失败")
        reopened = await manager.move_on(goal_id, "重新核对权限")
        assert reopened["status"] is GoalStatus.ACTIVE
        assert reopened["steps"][1]["result"] == "复测仍然失败"

        restored = AgentGoalManager(AgentStore(tmp_path))
        assert await restored.get_goal(goal_id) == reopened
        assert (await restored.list_goals())[0]["working_on"] == "重新核对权限"

    asyncio.run(run())


def test_completed_goal_may_be_marked_active(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal = await manager.create_goal("确认安排", "核对时间")
        goal_id = goal["id"]
        completed = await manager.set_goal_status(goal_id, "DONE", "已确认")
        reopened = await manager.set_goal_status(goal_id, "ACTIVE")
        assert reopened["status"] is GoalStatus.ACTIVE
        assert reopened["steps"] == completed["steps"]
        resumed = await manager.move_on(goal_id, "再次确认")
        assert resumed["steps"][0]["result"] == "已确认"

    asyncio.run(run())


def test_external_tool_task_links_to_dispatch_step(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        agent_module, "SETTING_CFG", SimpleNamespace(Agent=SimpleNamespace(AgentTaskRetryLimit=3))
    )

    def read_log(path: str) -> str:
        return path

    async def run() -> None:
        agent = BaseAgent.__new__(BaseAgent)
        agent._store = AgentStore(tmp_path)
        agent._goals = AgentGoalManager(agent._store)
        agent._persistence_lock = asyncio.Lock()
        agent._history = AgentHistoryManager(max_history=20)
        agent._task_queue = AgentTaskQueue(max_accomplished_task=10)
        agent.task_runner = SimpleNamespace(adjust_worker=AsyncMock())
        agent._skills = SimpleNamespace(
            skills={"example": SimpleNamespace(last_use=0)},
            tools_default_setting={},
        )
        agent._functions = {"read_log": read_log}
        agent._functions_name_mapping = {}
        agent._functions_source_mapping = {"read_log": {"example": "read_log"}}
        current_task: ContextVar[str] = ContextVar("current_task")
        parents: dict[str, AgentTask] = {}
        agent._last_call_ids = {}
        agent.get_self_id = current_task.get
        agent._get_task_lookup = lambda _schedule: parents

        async def dispatch(path: str, goal_id: str | None = None) -> None:
            parent = AgentTask(function={"read_log": read_log}, call_id=path)
            parents[parent.id] = parent
            agent._last_call_ids[path] = parent.id
            token = current_task.set(parent.id)
            try:
                await agent.run_external_tool(
                    "example", "read_log", {"path": path}, goal_id=goal_id
                )

            finally:
                current_task.reset(token)

        first = await agent._goals.create_goal("排查上传故障", "查日志")
        second = await agent._goals.create_goal("确认其他安排")
        await asyncio.gather(
            dispatch("upload.log", first["id"]),
            dispatch("schedule.log", second["id"]),
            dispatch("untracked.log"),
        )
        await agent._goals.move_on(first["id"], "验证结果")
        first_restored = await agent._goals.get_goal(first["id"])
        second_restored = await agent._goals.get_goal(second["id"])
        tasks = {task.input_params["path"]: task for task in agent._task_queue.tasks.values()}
        upload_task = tasks["upload.log"]
        schedule_task = tasks["schedule.log"]
        assert first_restored["tasks"] == [{"task_id": upload_task.id, "step_id": first["steps"][0]["id"]}]
        assert second_restored["tasks"] == [{"task_id": schedule_task.id, "step_id": None}]
        assert set(tasks) == {"upload.log", "schedule.log", "untracked.log"}
        assert set(agent._store.load_state().tasks["pending"]) == {upload_task.id, schedule_task.id}

        stored_goal = agent._store.get_goal(first["id"])
        assert stored_goal.working_on == "验证结果"
        assert stored_goal.steps[0].working_on == "查日志"
        assert stored_goal.tasks[0].task_id == upload_task.id
        assert agent._store.list_goals()[0].target == first["target"]

        with pytest.raises(ValueError, match="不存在"):
            await dispatch("missing.log", "unknown")
        await agent._goals.set_goal_status(second["id"], "DONE")
        with pytest.raises(ValueError, match="已结束"):
            await dispatch("closed.log", second["id"])
        assert len(agent._task_queue.tasks) == 3

    asyncio.run(run())


def test_reopened_goal_does_not_add_work_to_a_finished_step(tmp_path) -> None:
    async def run() -> None:
        store = AgentStore(tmp_path)
        manager = AgentGoalManager(store)
        goal = await manager.create_goal("完成安排", "核对时间")
        goal_id = goal["id"]
        await manager.set_goal_status(goal_id, "DONE")
        await manager.set_goal_status(goal_id, "ACTIVE")
        store.bind_goal_task(goal_id, "task", {"input_params": {}})
        reopened = await manager.get_goal(goal_id)
        assert reopened["tasks"] == [{"task_id": "task", "step_id": None}]
        assert reopened["steps"] == [{"id": goal["steps"][0]["id"], "working_on": "核对时间", "result": ""}]

    asyncio.run(run())


def test_goal_tables_can_be_added_without_replacing_agent_state(tmp_path) -> None:
    store = AgentStore(tmp_path)
    snapshot = AgentSnapshot(
        tasks={"pending": {}, "accomplished": {}},
        events=[{"id": "existing"}],
        context=None,
    )
    store.save_state(snapshot)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.executescript("""
            DROP TABLE goal_tasks;
            DROP TABLE goals;
            PRAGMA user_version=1;
        """)

    manager = AgentGoalManager(AgentStore(tmp_path))
    created = asyncio.run(manager.create_goal("验证已有存档"))
    assert asyncio.run(manager.get_goal(created["id"])) == created
    assert store.load_state().events == snapshot.events


def test_goal_skill_registers_its_tools_without_changing_external_arguments(tmp_path) -> None:
    agent = BaseAgent.__new__(BaseAgent)
    agent._goals = AgentGoalManager(AgentStore(tmp_path))
    agent._functions = {}
    agent._functions_name_mapping = {}
    agent._functions_source_mapping = {}
    agent._skills = SkillManager(tmp_path, "default", agent.register_function, lambda _: None)
    root = BASE_SKILL_DIR / "goal"
    agent._skills.install_skill(str(root))

    agent._load_goal_skill()

    skill = agent._skills.skills["goal"]
    assert skill.root == root
    assert set(skill.tools) == {"create_goal", "get_goal", "list_goals", "move_on", "set_goal_status"}
    assert agent._skills.tools_default_setting["goal"]["move_on"] == {"wait": True, "callback": "CALL"}
    status = agent.load_external_tool("goal", "set_goal_status")["parameters"]["properties"]["status"]
    assert "FAIL" in status["enum"]
    schema = build_tool_payloads(agent.run_external_tool)["openai"]["function"]["parameters"]
    assert "goal_id" in schema["properties"]
    assert "goal_id" not in schema["required"]
