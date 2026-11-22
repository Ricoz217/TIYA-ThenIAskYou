import asyncio
import json

import pytest

from TIYA.LLM_connect import Context, TextPrompt, ToolCall, ToolResponse
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_skill import SkillManager
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_structure import AgentContext, AgentHistory, AgentHistoryManager, HistoryType
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.agent_tools.refold.tools.agent_refold import AgentRefold
from TIYA.config import BASE_SKILL_DIR
from TIYA.utils import timestamp2text


def test_refold_lists_retained_windows_and_uses_the_unique_anchor(tmp_path):
    async def run():
        contexts = AgentContext(2)
        history = AgentHistoryManager(20)
        before = TextPrompt("user", "第一次提到上传", create_time="105")
        later = TextPrompt("user", "已经提交复测", create_time="150")
        old = Context(before, later)
        contexts.window_history["200"] = old
        history.history.extend([
            AgentHistory(HistoryType.GOAL, {"action": "CREATE", "step_id": "step-1"}, "goal-1", "110"),
            AgentHistory(HistoryType.GOAL, {"action": "STEP_START", "step_id": "step-2"}, "goal-1", "120"),
            AgentHistory(HistoryType.TASK_CREATE, {"call_id": "call-1"}, "task-1", "130"),
            AgentHistory(HistoryType.GOAL, {"action": "CLOSE", "step_id": None}, "goal-1", "160"),
            AgentHistory(HistoryType.TASK_DONE, {"call_id": "call-1"}, "task-1", "210"),
            AgentHistory(HistoryType.GOAL, {"action": "CREATE", "step_id": None}, "expired", "10"),
        ])
        refold = AgentRefold(contexts, history, AgentStore(tmp_path))

        assert await refold.list_windows() == [
            {"index": 1, "time": timestamp2text(200, "%Y-%m-%d %H:%M:%S"), "window": old.session_id},
        ]
        assert (await refold.list_entries(window=1, tail=1))[0]["id"] == later.id
        assert (await refold.list_entries(window=old.session_id, tail=1))[0]["id"] == later.id
        goal = await refold.list_entries(goal_id="goal-1", tail=2)
        assert [entry["kind"] for entry in goal] == ["TEXT", "GOAL_CREATE"]
        assert [entry["time"] for entry in goal] == [
            timestamp2text(105, "%Y-%m-%d %H:%M:%S"),
            timestamp2text(110, "%Y-%m-%d %H:%M:%S"),
        ]
        assert goal[0]["id"] == before.id and goal[-1]["step_id"] == "step-1"
        assert await refold.list_entries(step_id="step-1", tail=2) == goal
        assert (await refold.list_entries(step_id="step-2", tail=1))[0]["kind"] == "STEP_START"
        assert (await refold.list_entries(task_id="task-1", tail=1))[0]["kind"] == "TASK_CREATE"
        assert "第一次提到上传" not in str(goal)
        assert await refold.list_entries(window=1, tail=0) == []
        with pytest.raises(ValueError, match="保留"):
            await refold.list_entries(goal_id="expired")

        with pytest.raises(ValueError, match="一个"):
            await refold.list_entries(window=1, goal_id="goal-1")

    asyncio.run(run())


def test_refold_reads_exact_prompt_and_task_snapshots_through_goal_or_step(tmp_path):
    async def run():
        contexts = AgentContext(2)
        history = AgentHistoryManager(50)
        store = AgentStore(tmp_path)
        goals = AgentGoalManager(store, history)
        goal_id = await goals.create_goal("排查上传", "读取日志")
        step_id = (await goals.get_goal(goal_id))["steps"][0]["id"]
        store.bind_goal_task(goal_id, "task-1", None)
        task = {
            "function": "read_log", "input_params": {"path": "upload.log"},
            "call_id": "call-1", "status": "DONE", "results": {"result": "写权限不足"},
        }
        history.task_create({**task, "status": "PENDING", "results": {}}, "task-1")
        call = ToolCall("read_log", "call-1", {"path": "upload.log"})
        response = ToolResponse("read_log", "call-1", "写权限不足")
        contexts.current_window.append([call, response])
        history.task_done(task, "task-1")
        contexts.new()
        archived = contexts.to_dict()
        store.save_state(AgentSnapshot(
            {"pending": {}, "accomplished": {}},
            [event.to_dict() for event in history.history],
            archived["current"],
            archived["history"],
        ))
        saved = store.load_state()
        contexts = AgentContext(2)
        contexts.from_dict({"current": saved.context, "history": saved.context_history}, {})
        history = AgentHistoryManager(50)
        history.history.extend(AgentHistory.from_dict(event) for event in saved.events)
        refold = AgentRefold(contexts, history, store)

        directory = await refold.list_entries(window=1)
        assert any(entry["id"] == response.id and entry["call_id"] == "call-1" for entry in directory)
        page = await refold.refold(prompt_id=response.id, max_chars=12)
        assert page["text"] == str(response)[:12] and page["next_offset"] == 12
        remainder = await refold.refold(prompt_id=response.id, offset=12)
        assert page["text"] + remainder["text"] == str(response)
        assert remainder["next_offset"] is None

        for selector in ({"task_id": "task-1"}, {"goal_id": goal_id}, {"step_id": step_id}):
            result = await refold.refold(**selector)
            assert "upload.log" in result["text"] and "写权限不足" in result["text"]

        goal_result = await refold.refold(goal_id=goal_id)
        goal_data, _ = json.JSONDecoder().raw_decode(goal_result["text"])
        assert goal_data["goal_id"] == goal_id
        assert "id" not in goal_data

        history.history.clear()
        result = await refold.refold(step_id=step_id)
        assert "读取日志" in result["text"] and "task-1" in result["text"]
        with pytest.raises(ValueError, match="保留"):
            await refold.refold(prompt_id="missing")

    asyncio.run(run())


def test_refold_does_not_map_evicted_anchors_to_the_current_window(tmp_path):
    async def run():
        contexts = AgentContext(0)
        history = AgentHistoryManager(10)
        contexts.new()
        history.history.extend([
            AgentHistory(HistoryType.TASK_CREATE, {"call_id": "old-call"}, "old-task", "10"),
            AgentHistory(HistoryType.COMP_CONTEXT, "刷新 Context 窗口", event_time="20"),
            AgentHistory(HistoryType.TASK_CREATE, {"call_id": "new-call"}, "new-task", "30"),
        ])
        refold = AgentRefold(contexts, history, AgentStore(tmp_path))
        assert await refold.list_windows() == []
        assert (await refold.list_entries(window=0, tail=1))[0]["task_id"] == "new-task"
        with pytest.raises(ValueError, match="保留"):
            await refold.list_entries(task_id="old-task")

    asyncio.run(run())


def test_refold_orders_anchors_with_equal_timestamps_at_window_rollover(tmp_path):
    async def run():
        contexts = AgentContext(2)
        history = AgentHistoryManager(10)
        prior = TextPrompt("user", "归档窗口里的消息", create_time="190")
        contexts.window_history["200"] = Context(prior)
        before = AgentHistory(HistoryType.TASK_CREATE, {"call_id": "old-call"}, "old-task", "200")
        marker = AgentHistory(
            HistoryType.COMP_CONTEXT, {"session_id": contexts.current_window.session_id}, event_time="200",
        )
        after = AgentHistory(HistoryType.TASK_CREATE, {"call_id": "new-call"}, "new-task", "200")
        history.history.extend((before, marker, after))
        refold = AgentRefold(contexts, history, AgentStore(tmp_path))
        assert [entry["id"] for entry in await refold.list_entries(task_id="old-task")] == [prior.id, before.id]
        assert [entry["id"] for entry in await refold.list_entries(task_id="new-task")] == [after.id]

        history.history.remove(marker)
        history.history.remove(after)
        assert [entry["id"] for entry in await refold.list_entries(task_id="old-task")] == [prior.id, before.id]

    asyncio.run(run())


def test_refold_skill_registers_three_read_only_tools(tmp_path):
    agent = BaseAgent.__new__(BaseAgent)
    agent._context = AgentContext(2)
    agent._history = AgentHistoryManager(10)
    agent._store = AgentStore(tmp_path)
    agent._functions = {}
    agent._functions_name_mapping = {}
    agent._functions_source_mapping = {}
    agent._skills = SkillManager(tmp_path, "default", agent.register_function, lambda name: None)
    agent._skills.install_skill(str(BASE_SKILL_DIR / "refold"))
    agent._load_refold_skill()
    names = {"list_windows", "list_entries", "refold"}
    assert set(agent._skills.skills["refold"].tools) == names
    assert all(isinstance(agent.load_external_tool("refold", name), dict) for name in names)
