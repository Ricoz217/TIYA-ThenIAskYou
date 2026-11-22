import asyncio
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from TIYA.agent import agent as agent_module
from TIYA.agent import agent_runtime, agent_structure
from TIYA.agent.agent import BaseAgent
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager, GoalStatus
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_skill import SkillManager
from TIYA.agent.agent_structure import AgentHistoryManager, AgentTask, AgentTaskQueue
from TIYA.config import BASE_SKILL_DIR, DEFAULT_SETTING
from TIYA.llm.tool_schema import build_tool_payloads


def test_goal_records_are_append_only_and_survive_restart(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal_id = await manager.create_goal("排查上传失败")
        assert isinstance(goal_id, str) and goal_id
        empty_goal = await manager.get_goal(goal_id)
        assert empty_goal == {
            "goal_id": goal_id,
            "target": "排查上传失败",
            "status": GoalStatus.ACTIVE,
            "working_on": None,
            "result": None,
            "steps": [],
        }

        started = await manager.move_on(goal_id, "查日志")
        assert started["prev_step"] is None
        assert started["new_step"]["tasks"] == []
        next_step = await manager.move_on(goal_id, "验证修复", "发现权限配置错误")
        assert next_step["prev_step"] == {
            "id": started["new_step"]["id"],
            "working_on": "查日志",
            "tasks": [],
            "result": "发现权限配置错误",
        }
        closed = await manager.set_goal_status(goal_id, "FAIL", "复测仍然失败")
        assert closed["result"] == "复测仍然失败"
        assert closed["steps"][1]["result"] == ""
        reopened = await manager.move_on(goal_id, "重新核对权限")
        assert reopened["prev_step"] == closed["steps"][1]

        restored = AgentGoalManager(AgentStore(tmp_path))
        restored_goal = await restored.get_goal(goal_id)
        assert restored_goal["status"] is GoalStatus.ACTIVE
        assert restored_goal["steps"][-1] == reopened["new_step"]
        assert restored_goal["result"] == "复测仍然失败"
        assert (await restored.list_goals())["goals"][0]["working_on"] == "重新核对权限"

    asyncio.run(run())


def test_completed_goal_may_be_marked_active(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal_id = await manager.create_goal("确认安排", "核对时间")
        await manager.move_on(goal_id, "通知参会人", "已核对时间")
        completed = await manager.set_goal_status(goal_id, "DONE", "已确认")
        reopened = await manager.set_goal_status(goal_id, "ACTIVE")
        assert reopened["status"] is GoalStatus.ACTIVE
        assert reopened["steps"] == completed["steps"]
        assert reopened["result"] == "已确认"
        resumed = await manager.move_on(goal_id, "再次确认")
        assert resumed["prev_step"] == completed["steps"][-1]

    asyncio.run(run())


@pytest.mark.parametrize(("previous_result", "updated_result"), [
    (None, "补写步骤结果"),
    ("旧步骤结果", "修订步骤结果"),
    ("旧步骤结果", None),
])
def test_move_on_can_update_the_previous_step_when_reopening(tmp_path, previous_result, updated_result) -> None:
    async def run() -> None:
        store = AgentStore(tmp_path)
        manager = AgentGoalManager(store)
        goal_id = await manager.create_goal("排查上传失败", "第一次验证")
        if previous_result is not None:
            store.update_goal(goal_id, lambda goal: goal.steps[-1].finish(previous_result))

        closed = await manager.set_goal_status(goal_id, "FAIL", "上次复测失败")
        assert closed["steps"][-1]["result"] == (previous_result or "")

        moved = await manager.move_on(goal_id, "再次验证", updated_result)
        expected = previous_result if updated_result is None else updated_result
        assert moved["prev_step"] == {**closed["steps"][-1], "result": expected}
        assert moved["new_step"]["working_on"] == "再次验证"
        assert moved["new_step"]["result"] is None

        restored = await AgentGoalManager(AgentStore(tmp_path)).get_goal(goal_id)
        assert restored["status"] is GoalStatus.ACTIVE
        assert restored["result"] == closed["result"]
        assert restored["steps"] == [moved["prev_step"], moved["new_step"]]

    asyncio.run(run())


def test_goal_can_record_an_overall_result_without_any_steps(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal_id = await manager.create_goal("确认安排")
        completed = await manager.set_goal_status(goal_id, "DONE", "安排无变更")
        assert completed["result"] == "安排无变更"
        assert completed["steps"] == []
        assert await manager.get_goal(goal_id) == completed

    asyncio.run(run())


def test_goal_operations_mark_the_agent_timeline(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(Agent=SimpleNamespace(**DEFAULT_SETTING["Agent"]))
    for module in (agent_module, agent_runtime, agent_structure):
        monkeypatch.setattr(module, "SETTING_CFG", settings)

    async def run() -> None:
        agent = BaseAgent("test", tmp_path)
        goals = agent._goals
        goal_id = await goals.create_goal("排查上传失败", "核对日志")
        first_step_id = (await goals.get_goal(goal_id))["steps"][0]["id"]
        agent._history.user_ask({"message": "再做一次复测"})
        moved = await goals.move_on(goal_id, "复测", "日志已确认")
        await goals.set_goal_status(goal_id, "WAITING")
        await goals.set_goal_status(goal_id, "DONE", "复测成功")
        await goals.set_goal_status(goal_id, "DONE", "补充结果")
        await goals.set_goal_status(goal_id, "ACTIVE")
        await goals.set_goal_status(goal_id, "CANCELED")
        with pytest.raises(ValueError, match="不存在"):
            await goals.move_on("missing", "复测")

        empty_id = await goals.create_goal("等待后续安排")
        agent._store.save_state(agent._persistence_snapshot())
        events = agent._store.load_state().events
        assert [(event["event_type"], event["event_id"], event["event_data"]) for event in events] == [
            ("GOAL", goal_id, {"action": "CREATE", "step_id": first_step_id}),
            ("USER_ASK", "", {"message": "再做一次复测"}),
            ("GOAL", goal_id, {"action": "STEP_START", "step_id": moved["new_step"]["id"]}),
            ("GOAL", goal_id, {"action": "CLOSE", "step_id": None}),
            ("GOAL", goal_id, {"action": "CLOSE", "step_id": None}),
            ("GOAL", empty_id, {"action": "CREATE", "step_id": None}),
        ]
        await agent.control.close()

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
        initial = await agent._goals.get_goal(first)
        await asyncio.gather(
            dispatch("upload.log", first),
            dispatch("schedule.log", second),
            dispatch("untracked.log"),
        )
        moved = await agent._goals.move_on(first, "验证结果")
        first_restored = await agent._goals.get_goal(first)
        second_restored = await agent._goals.get_goal(second)
        tasks = {task.input_params["path"]: task for task in agent._task_queue.tasks.values()}
        upload_task = tasks["upload.log"]
        schedule_task = tasks["schedule.log"]
        assert moved["prev_step"]["tasks"] == [upload_task.id]
        assert first_restored["steps"][0]["tasks"] == [upload_task.id]
        assert first_restored["steps"][0]["id"] == initial["steps"][0]["id"]
        assert first_restored["steps"][1]["tasks"] == []
        assert second_restored["steps"] == []
        assert agent._store.get_goal(second).tasks[0].task_id == schedule_task.id
        assert agent._store.get_goal(second).tasks[0].step_id is None
        assert set(tasks) == {"upload.log", "schedule.log", "untracked.log"}
        assert set(agent._store.load_state().tasks["pending"]) == {upload_task.id, schedule_task.id}

        stored_goal = agent._store.get_goal(first)
        assert stored_goal.goal_id == first
        assert stored_goal.working_on == "验证结果"
        assert stored_goal.steps[0].working_on == "查日志"
        assert stored_goal.tasks[0].task_id == upload_task.id
        summary = agent._store.list_goals()[0]
        assert summary.goal_id == first and summary.target == initial["target"]

        with pytest.raises(ValueError, match="不存在"):
            await dispatch("missing.log", "unknown")
        await agent._goals.set_goal_status(second, "DONE")
        with pytest.raises(ValueError, match="已结束"):
            await dispatch("closed.log", second)
        assert len(agent._task_queue.tasks) == 3

    asyncio.run(run())


def test_reopened_goal_does_not_add_work_to_a_finished_step(tmp_path) -> None:
    async def run() -> None:
        store = AgentStore(tmp_path)
        manager = AgentGoalManager(store)
        goal_id = await manager.create_goal("完成安排", "核对时间")
        goal = await manager.get_goal(goal_id)
        await manager.set_goal_status(goal_id, "DONE")
        await manager.set_goal_status(goal_id, "ACTIVE")
        store.bind_goal_task(goal_id, "task", {"input_params": {}})
        reopened = await manager.get_goal(goal_id)
        assert store.get_goal(goal_id).tasks[0].step_id is None
        assert reopened["steps"] == [
            {"id": goal["steps"][0]["id"], "working_on": "核对时间", "tasks": [], "result": ""}
        ]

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
    assert asyncio.run(manager.get_goal(created))["goal_id"] == created
    assert store.load_state().events == snapshot.events


def test_existing_goal_steps_are_preserved_when_adding_overall_result(tmp_path) -> None:
    async def run() -> None:
        store = AgentStore(tmp_path)
        manager = AgentGoalManager(store)
        goal_id = await manager.create_goal("已有目标", "检查日志")
        store.bind_goal_task(goal_id, "existing-task", {"input_params": {}})
        await manager.move_on(goal_id, "验证结论", "日志已确认")

        with closing(sqlite3.connect(store.path)) as connection, connection:
            connection.executescript("""
                CREATE TABLE goals_v2 (
                    sequence INTEGER PRIMARY KEY,
                    id TEXT NOT NULL UNIQUE,
                    target TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps TEXT NOT NULL
                );
                INSERT INTO goals_v2 SELECT sequence, id, target, status, steps FROM goals;
                DROP TABLE goals;
                ALTER TABLE goals_v2 RENAME TO goals;
                PRAGMA user_version=2;
            """)

        restored = AgentGoalManager(AgentStore(tmp_path))
        existing = await restored.get_goal(goal_id)
        assert existing["result"] is None
        assert existing["steps"][0]["result"] == "日志已确认"
        assert existing["steps"][0]["tasks"] == ["existing-task"]
        completed = await restored.set_goal_status(goal_id, "DONE", "目标已达成")
        assert completed["result"] == "目标已达成"
        assert completed["steps"][0] == existing["steps"][0]

    asyncio.run(run())


def test_list_goals_returns_the_last_requested_goals_in_creation_order(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        goal_ids = [await manager.create_goal(f"Goal {index}") for index in range(12)]

        overview = await manager.list_goals()
        assert [goal["goal_id"] for goal in overview["goals"]] == goal_ids[-10:]
        assert overview["message"]
        limited = await manager.list_goals(tail=2)
        assert [goal["goal_id"] for goal in limited["goals"]] == goal_ids[-2:]
        empty = await manager.list_goals(tail=0)
        assert empty["goals"] == []
        assert empty["message"]
        with pytest.raises(ValueError, match="tail"):
            await manager.list_goals(tail=-1)

    asyncio.run(run())


def test_list_goals_explains_when_no_goals_exist(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        assert await manager.list_goals() == {"goals": [], "message": "当前还没有目标"}
        assert await manager.list_goals(tail=0) == {"goals": [], "message": "当前还没有目标"}

        await manager.create_goal("已有目标")
        assert await manager.list_goals(tail=0) == {"goals": [], "message": "返回 0 个目标"}

    asyncio.run(run())


def test_list_active_goals_returns_all_active_and_waiting_goals(tmp_path) -> None:
    async def run() -> None:
        manager = AgentGoalManager(AgentStore(tmp_path))
        active_ids = [await manager.create_goal(f"目标 {index}") for index in range(11)]
        waiting_id = await manager.create_goal("等待确认", "等待对方回复")
        await manager.set_goal_status(waiting_id, "WAITING")
        for status in ("DONE", "FAIL", "CANCELED"):
            closed_id = await manager.create_goal(status)
            await manager.set_goal_status(closed_id, status)

        active = await manager.list_active_goals()
        assert [goal["goal_id"] for goal in active] == [*active_ids, waiting_id]
        assert active[-1] == {
            "goal_id": waiting_id,
            "target": "等待确认",
            "status": GoalStatus.WAITING,
            "working_on": "等待对方回复",
            "result": None,
        }

    asyncio.run(run())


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
    tail = agent.load_external_tool("goal", "list_goals")["parameters"]["properties"]["tail"]
    assert tail["type"] == "integer"
    assert tail["default"] == 10
    assert tail["description"]
    schema = build_tool_payloads(agent.run_external_tool)["openai"]["function"]["parameters"]
    assert "goal_id" in schema["properties"]
    assert "goal_id" not in schema["required"]
