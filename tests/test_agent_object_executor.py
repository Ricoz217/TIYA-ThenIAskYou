from __future__ import annotations

import asyncio
import inspect
import json
import sys
import threading
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import TIYA.agent.agent_object_tool as object_tool_module
import TIYA.agent.agent_skill as skill_module
from TIYA.agent.agent_object_tool import AgentObjectToolManager, ObjectToolError
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_structure import AgentTask, AgentTaskQueue
from TIYA.agent.agent_skill import ObjectToolsMethods, SkillManager
from TIYA.llm.tool_schema import build_tool_payloads


request_context = ContextVar("object_executor_request", default="unset")


async def execute_method(manager, object_id, method_name, arguments):
    agent = object.__new__(BaseAgent)
    agent._skills = SimpleNamespace(OBJECT_TOOL=manager)
    agent._task_queue = AgentTaskQueue(max_accomplished_task=100)
    agent._schedule_tasks = SimpleNamespace(tasks={})
    agent._history = Mock()
    agent.task_runner = SimpleNamespace(adjust_worker=AsyncMock())
    parent = AgentTask(function={"object_method_executor": agent.object_method_executor}, call_id="call-1")
    agent._task_queue.tasks[parent.id] = parent
    agent._last_call_ids = {parent.call_id: parent.id}
    token = agent._task_queue.task_context.set(parent.id)
    try:
        await agent.object_method_executor(object_id, method_name, arguments)
        task = agent._task_queue.tasks[agent._last_call_ids[parent.call_id]]
        try:
            function = next(iter(task.function.values()))
            if inspect.iscoroutinefunction(function):
                return await function(**task.input_params)

            return await asyncio.to_thread(function, **task.input_params)

        except ObjectToolError:
            return task.results["result"]

    finally:
        agent._task_queue.task_context.reset(token)


class Child:
    def again(self) -> Child:
        return self


class Session:
    def __init__(self):
        self.child_object = Child()
        self.calls = []

    def sync(self, value: int = 3) -> dict:
        self.calls.append(value)
        return {"value": value, "thread": threading.get_ident(), "context": request_context.get()}

    async def async_method(self, value: int) -> dict:
        await asyncio.sleep(0)
        return {"value": value, "thread": threading.get_ident()}

    def child(self, empty: bool = False) -> Child | None:
        return None if empty else self.child_object

    def mismatch(self) -> Child:
        return {"usable": True}

    def illegal(self) -> Child:
        return object()

    def fail(self) -> None:
        raise ValueError("method failed")

    async def async_fail(self) -> None:
        raise RuntimeError("async method failed")

    async def cancel(self) -> None:
        raise asyncio.CancelledError()

    def required(self, name: str) -> str:
        self.calls.append(name)
        return name

    @classmethod
    def named(cls, name: str) -> str:
        return f"{cls.__name__}:{name}"

    @staticmethod
    def count(value: int) -> int:
        return value + 1

    def blocked(self) -> None:
        raise AssertionError("blocked method was executed")


@pytest.fixture
def managed_session(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(object_tool_module.time, "time", lambda: clock[0])
    monkeypatch.setattr(object_tool_module, "SETTING_CFG", SimpleNamespace(
        Agent=SimpleNamespace(DefaultHookObjectTTL=60),
    ))
    methods = {
        name: raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
        for name, raw in vars(Session).items()
        if not name.startswith("_") and name != "blocked"
    }
    manager = AgentObjectToolManager()
    manager.set_method_catalog("demo", {
        Session: ObjectToolsMethods(Session, methods, {
            "child": [Child], "mismatch": [Child], "illegal": [Child],
        }),
        Child: ObjectToolsMethods(Child, {"again": Child.again}, {"again": [Child]}),
    })
    session = Session()
    object_id = manager.create_proxy(session, "demo", "create")
    clock[0] = 110.0
    return manager, object_id, session, clock


@pytest.mark.parametrize("method_name", ["sync", "async_method"])
def test_executor_converts_results_on_the_method_thread(managed_session, monkeypatch, method_name):
    manager, object_id, _, clock = managed_session
    main_thread = threading.get_ident()
    conversions = []
    convert = manager._convert_result

    def checked_convert(*args):
        conversions.append(threading.get_ident())
        return convert(*args)

    monkeypatch.setattr(manager, "_convert_result", checked_convert)
    token = request_context.set("request-1")
    try:
        response = asyncio.run(execute_method(manager, object_id, method_name, {"value": 7}))

    finally:
        request_context.reset(token)

    assert response["exceptions"] == []
    assert response["result"]["value"] == 7
    assert (response["result"]["thread"] == main_thread) == (method_name == "async_method")
    if method_name == "sync":
        assert response["result"]["context"] == "request-1"

    assert conversions == [response["result"]["thread"]]
    assert response["object_id"] == object_id
    assert response["object_class_name"] == "Session"
    assert response["source_skill_name"] == "demo"
    assert response["source_tool_name"] == "create"
    assert response["message"]
    assert manager._hook_objects[object_id].renewal_time == clock[0]
    assert not manager.object_tools
    json.dumps(response, allow_nan=False)


def test_executor_reuses_child_identity_and_supports_chained_calls(managed_session):
    manager, object_id, session, _ = managed_session
    response = asyncio.run(execute_method(manager, object_id, "child", {}))
    child_id = response["result"]
    assert response["exceptions"] == []
    assert child_id.startswith("obj:demo:child:")
    assert manager._hook_objects[child_id]._hook_object is session.child_object
    assert response["message"] == f"对象方法执行成功，已将结果对象转换为 object_id {child_id}"

    again = asyncio.run(execute_method(manager, child_id, "again", {}))
    assert again["result"] == child_id
    assert again["exceptions"] == []
    assert again["message"] == f"对象方法执行成功，已将结果对象转换为 object_id {child_id}"
    assert not manager.object_tools


@pytest.mark.parametrize(("method", "arguments", "expected"), [
    ("child", {"empty": True}, None),
    ("mismatch", {}, {"usable": True}),
    ("named", {"name": "example"}, "Session:example"),
    ("count", {"value": 4}, 5),
])
def test_executor_preserves_plain_results_and_binds_descriptors(managed_session, method, arguments, expected):
    manager, object_id, _, _ = managed_session
    response = asyncio.run(execute_method(manager, object_id, method, arguments))
    assert response["exceptions"] == []
    assert response["result"] == expected
    assert response["message"] == "对象方法执行成功"


def test_executor_uses_parameter_defaults(managed_session):
    manager, object_id, session, _ = managed_session
    response = asyncio.run(execute_method(manager, object_id, "sync", {}))
    assert response["result"]["value"] == 3
    assert session.calls == [3]


@pytest.mark.parametrize(("method", "arguments"), [
    ("sync", {"value": "wrong"}),
    ("sync", {"unexpected": 1}),
    ("sync", []),
    ("required", {}),
    ("blocked", {}),
    ("_private", {}),
    ("missing", {}),
    ("fail", {}),
    ("async_fail", {}),
    ("illegal", {}),
])
def test_executor_returns_errors_without_renewing(managed_session, method, arguments):
    manager, object_id, session, _ = managed_session
    response = asyncio.run(execute_method(manager, object_id, method, arguments))
    assert response["exceptions"]
    assert all(isinstance(error, str) for error in response["exceptions"])
    assert response["result"] is None
    assert response["message"]
    assert manager._hook_objects[object_id].renewal_time == 100.0
    assert session.calls == []
    json.dumps(response, allow_nan=False)


@pytest.mark.parametrize("expired", [False, True])
def test_executor_returns_missing_and_expired_object_errors(managed_session, expired):
    manager, object_id, _, clock = managed_session
    if expired:
        clock[0] = 160.0

    else:
        object_id = "missing-id"

    response = asyncio.run(execute_method(manager, object_id, "sync", {}))
    assert response["object_id"] == object_id
    assert response["exceptions"]
    assert response["result"] is None
    json.dumps(response, allow_nan=False)


def test_executor_rejects_changed_descriptor_without_reading_property(managed_session, monkeypatch):
    manager, object_id, _, _ = managed_session

    def getter(self):
        raise AssertionError("property was read")

    monkeypatch.setattr(Session, "sync", property(getter))
    response = asyncio.run(execute_method(manager, object_id, "sync", {}))
    assert response["exceptions"]
    assert "ObjectToolAttributeError" in response["exceptions"][0]


def test_executor_propagates_cancellation_without_renewing(managed_session):
    manager, object_id, _, _ = managed_session
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(execute_method(manager, object_id, "cancel", {}))

    assert manager._hook_objects[object_id].renewal_time == 100.0


def test_executor_schema_documents_arguments_and_result():
    schema = build_tool_payloads(object.__new__(BaseAgent).object_method_executor)["openai"]["function"]
    assert all(field.get("description") for field in schema["parameters"]["properties"].values())


@pytest.mark.parametrize("on_startup", [False, True])
@pytest.mark.parametrize("with_exports", [False, True])
def test_executor_uses_recursively_discovered_skill_methods(tmp_path, monkeypatch, on_startup, with_exports):
    monkeypatch.setattr(object_tool_module, "SETTING_CFG", SimpleNamespace(
        Agent=SimpleNamespace(DefaultHookObjectTTL=60),
    ))
    base_dir = tmp_path / "builtin"
    base_dir.mkdir()
    monkeypatch.setattr(skill_module, "BASE_SKILL_DIR", base_dir)
    agent = object.__new__(BaseAgent)
    agent._functions = {}
    agent._functions_source_mapping = {}
    agent._functions_name_mapping = {}
    agent.tools = {}
    skills = SkillManager(tmp_path / "agent", "default", agent.register_function, lambda _: None, lambda _: None)
    agent._skills = skills

    skill_name = "executor_demo"
    skill_dir = (skills.skills_dir if on_startup else tmp_path) / skill_name
    tools_dir = skill_dir / "tools"
    tools_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: executor_demo\ndescription: demo\n---\n# Usage\n",
        encoding="utf-8",
    )
    exports = "__all__ = ['create', 'ping', 'nested', 'blocked', '_ping', 'Child']\n" if with_exports else ""
    (tools_dir / "__init__.py").write_text(
        "from __future__ import annotations\n"
        "class Child:\n"
        "    async def again(self) -> Child:\n"
        "        return self\n"
        "class Session:\n"
        "    def current(self) -> Child:\n"
        "        return Child()\n"
        "def create() -> Session:\n"
        "    return Session()\n"
        "def _ping() -> str:\n"
        "    return 'pong'\n"
        "ping = _ping\n"
        "def nested() -> list[Child]:\n"
        "    return []\n"
        "def blocked() -> str:\n"
        "    return ''\n"
        "def helper() -> str:\n"
        "    return ''\n"
        + exports,
        encoding="utf-8",
    )
    (skill_dir / "tools.json").write_text('{"blacklist": ["blocked"]}', encoding="utf-8")
    if on_startup:
        skills.initiate()

    else:
        skills.install_skill(str(skill_dir))

    skill = skills.skills[skill_name]
    manager = skills.OBJECT_TOOL
    external_tools = agent.list_external_tools()["external tools"]
    expected_tools = {"create", "ping"} if with_exports else {"create", "ping", "helper"}
    assert {tool["tool_name"] for tool in external_tools[skill_name]} == expected_tools
    assert set(skill.tools) == expected_tools
    assert not agent.tools
    assert agent.load_external_tool(skill_name, "create")["returns"] == {"type": "string"}
    ping_name = agent._get_call_name("ping", skill_name)
    assert skill.tools_name_mapping[ping_name] == "ping"
    assert agent._functions[ping_name]() == "pong"
    create_name = agent._get_call_name("create", skill_name)
    assert skill.object_tools["create"] is agent._functions[create_name].__wrapped__
    object_id = agent._functions[create_name]()
    response = asyncio.run(execute_method(manager, object_id, "current", {}))
    assert response["exceptions"] == []
    child_id = response["result"]
    again = asyncio.run(execute_method(manager, child_id, "again", {}))
    assert again["exceptions"] == []
    assert again["result"] == child_id
    assert set(manager.object_tools[skill.name]) == {"create"}


def test_empty_package_exports_expose_no_tools(tmp_path):
    (tmp_path / "__init__.py").write_text(
        "__all__ = []\nclass Page: pass\ndef browse(): pass\n",
        encoding="utf-8",
    )

    tools, classes = SkillManager._getmember_from_python_package("empty_exports", tmp_path)

    assert not tools
    assert set(classes) == {"Page"}


@pytest.mark.parametrize(("exports", "error", "match"), [
    ("'browse'", TypeError, "__all__"),
    ("[None]", TypeError, "__all__"),
    ("['brose']", ImportError, "brose"),
])
def test_invalid_package_exports_report_the_error(tmp_path, exports, error, match):
    (tmp_path / "__init__.py").write_text(
        f"__all__ = {exports}\ndef browse(): pass\n",
        encoding="utf-8",
    )

    with pytest.raises(error, match=match):
        SkillManager._getmember_from_python_package("invalid_exports", tmp_path)

    assert SkillManager._skill_tools_module_name("invalid_exports", tmp_path) not in sys.modules

