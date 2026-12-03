from __future__ import annotations

import asyncio
import gc
import inspect
import json
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import TIYA.agent.agent as agent_module
import TIYA.agent.agent_object_tool as object_module
import TIYA.agent.agent_runtime as runtime_module
from TIYA.agent.agent import BaseAgent
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.agent.agent_object_tool import AgentObjectToolManager, ObjectToolError
from TIYA.agent.agent_skill import SKILL, ObjectToolsMethods, SkillManager
from TIYA.agent.agent_store import AgentStore
from TIYA.agent.agent_structure import AgentTask, AgentTaskQueue, CallbackMode, TaskStatus
from TIYA.LLM_connect import Prompts, ToolCall, build_tool_payloads


class Page:
    def __init__(self):
        self.calls = 0

    async def title(self) -> str:
        self.calls += 1
        return "example"

    async def fail(self) -> str:
        self.calls += 1
        raise ValueError("page failed")

    def sync_title(self) -> str:
        self.calls += 1
        return "sync example"


class GoalObject:
    async def make_child(self) -> GoalObject:
        return GoalObject()

    def make_child_sync(self) -> GoalObject:
        return GoalObject()

    def return_self(self) -> GoalObject:
        return self

    def label(self) -> str:
        return "example"


@pytest.fixture
def object_agent(monkeypatch):
    monkeypatch.setattr(runtime_module, "_log", Mock())
    monkeypatch.setattr(object_module, "SETTING_CFG", SimpleNamespace(
        Agent=SimpleNamespace(DefaultHookObjectTTL=3600),
    ))
    monkeypatch.setattr(agent_module, "SETTING_CFG", SimpleNamespace(
        Agent=SimpleNamespace(AgentTaskRetryLimit=3),
    ))
    monkeypatch.setattr(runtime_module, "SETTING_CFG", SimpleNamespace(
        Agent=SimpleNamespace(AgentWorkerTimeout=1),
    ))
    manager = AgentObjectToolManager()
    directory = ObjectToolsMethods(Page, {
        "title": Page.title, "fail": Page.fail, "sync_title": Page.sync_title,
    })
    manager.set_method_catalog("demo", {Page: directory})
    page = Page()
    object_id = manager.create_proxy(page, "demo", "create")
    agent = object.__new__(BaseAgent)
    agent._skills = SimpleNamespace(OBJECT_TOOL=manager)
    agent._functions = {"object_method_executor": agent.object_method_executor}
    agent._functions_name_mapping = {}
    agent._functions_source_mapping = {}
    agent.functions_default_setting = {
        "object_method_executor": {"wait": True, "callback": "EXCEPTION"},
    }
    agent._last_call_ids = {}
    agent._history = Mock()
    agent._logger = Mock()
    agent._task_queue = AgentTaskQueue(max_accomplished_task=100)
    agent._schedule_tasks = SimpleNamespace(tasks={})
    agent.task_runner = SimpleNamespace(adjust_worker=AsyncMock())
    agent.save_agent_async = AsyncMock()
    return agent, manager, directory, page, object_id


async def submit_from_parent(agent, object_id, method_name="title", arguments=None, *, goal_id=None):
    parent = AgentTask(function={"object_method_executor": agent.object_method_executor}, call_id="call-1")
    agent._task_queue.tasks[parent.id] = parent
    agent._last_call_ids[parent.call_id] = parent.id
    token = agent._task_queue.task_context.set(parent.id)
    try:
        options = {"goal_id": goal_id} if goal_id is not None else {}
        return await agent.object_method_executor(object_id, method_name, arguments or {}, **options)

    finally:
        agent._task_queue.task_context.reset(token)


def worker_host(agent, callback):
    async def run_blocking(function, *args):
        return await asyncio.get_running_loop().run_in_executor(runtime_module.AGENT_EXECUTOR, function, *args)

    host = SimpleNamespace(
        manager=agent._task_queue, callback=callback, run_blocking=run_blocking,
        pause_event=asyncio.Event(), task_mapping={}, workers=[],
    )
    host.pause_event.set()
    return host


@pytest.mark.parametrize(("error_type", "expected_attempts"), [
    (TypeError, 1), (ValueError, 1), (KeyError, 1),
    (PermissionError, 1), (FileExistsError, 1), (NotImplementedError, 1),
    (ConnectionError, 2),
])
def test_worker_retries_only_retryable_failures(object_agent, error_type, expected_attempts):
    async def scenario():
        agent, _, _, _, _ = object_agent
        calls = 0

        async def tool():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise error_type("first attempt failed")

            return "done"

        callback = AsyncMock()
        host = worker_host(agent, callback)
        worker = runtime_module.Worker(host)
        task = AgentTask(function={"tool": tool}, retry_limit=3)
        try:
            await agent._task_queue.add(task)
            await asyncio.wait_for(task.event.wait(), timeout=2)
            await asyncio.sleep(0)
            assert calls == task.attempt == expected_attempts
            assert task.status is (TaskStatus.DONE if expected_attempts > 1 else TaskStatus.EXCEPTION)
            callback.assert_awaited_once()

        finally:
            await worker.kill(join=False)
            await worker.running_loop

    asyncio.run(scenario())


@pytest.mark.parametrize(("error_type", "status", "message"), [
    (RuntimeError, TaskStatus.EXCEPTION, "执行异常"),
    (TimeoutError, TaskStatus.TIMEOUT, "执行超时"),
])
def test_external_tool_parent_does_not_redispatch_a_failed_child(object_agent, error_type, status, message):
    async def scenario():
        agent, _, _, _, _ = object_agent
        calls = 0

        async def failing_tool():
            nonlocal calls
            calls += 1
            raise error_type("child failed")

        agent._functions.update(run_external_tool=agent.run_external_tool, failing_tool=failing_tool)
        agent._skills.skills = {}
        agent._skills.tools_default_setting = {"demo": {"failing_tool": {"wait": True}}}
        agent.functions_default_setting["run_external_tool"] = {"wait": True, "callback": "EXCEPTION"}
        host = worker_host(agent, AsyncMock())
        workers = [runtime_module.Worker(host), runtime_module.Worker(host)]
        host.workers.extend(workers)
        try:
            await asyncio.wait_for(agent.handle_response(Prompts(ToolCall(
                "run_external_tool", "call", {"source_name": "demo", "tool_name": "failing_tool"},
            ))), timeout=2)
            tasks = list(agent._get_task_lookup().values())
            parent = next(task for task in tasks if "run_external_tool" in task.function)
            children = [task for task in tasks if "failing_tool" in task.function]
            assert parent.attempt == 1
            assert len(children) == 1
            assert children[0].status is status
            assert calls == children[0].attempt == 3
            assert message in str(parent.exceptions[-1])

        finally:
            for worker in workers:
                await worker.kill(join=False)
                await worker.running_loop

    asyncio.run(scenario())


def test_only_object_executor_is_added_to_direct_tools(object_agent):
    agent, _, _, _, _ = object_agent
    agent.tools = {}
    agent._functions.clear()
    agent._load_internal_tools()
    assert agent.tools["object_method_executor"] == agent.object_method_executor
    assert agent._functions["object_method_executor"] == agent.object_method_executor
    assert not {"get_attr", "set_attr", "get_object_info", "get_object_method_schema"} & agent.tools.keys()
    schema = build_tool_payloads(agent.object_method_executor)["openai"]["function"]
    assert set(schema["parameters"]["properties"]) == {"object_id", "method_name", "arguments", "goal_id"}
    assert "goal_id" not in schema["parameters"]["required"]
    assert schema["returns"] == {"anyOf": [{"type": "object"}, {"type": "string"}]}


def test_object_info_lists_attribute_names_and_registered_methods(object_agent):
    class PageWithProperty(Page):
        @property
        def url(self) -> str:
            raise AssertionError("object info must not evaluate the property")

    _, manager, _, _, _ = object_agent
    directory = ObjectToolsMethods(PageWithProperty, {"title": PageWithProperty.title})
    manager.set_method_catalog("demo", {PageWithProperty: directory})
    object_id = manager.create_proxy(PageWithProperty(), "demo", "create")

    info = manager.get_object_info(object_id)

    assert info["object_class_name"] == "PageWithProperty"
    proxy = manager._get_object_proxy(object_id)
    assert proxy.class_name == info["object_class_name"]
    assert proxy.expire_at() == info["expired_at"]
    assert info["attributes"] == ["calls", "url"]
    assert info["methods"] == ["title"]
    assert manager.get_object_method_schema(object_id, "title")["schema"]["name"] == "title"


def test_object_tools_skill_uses_external_tool_chain(object_agent, tmp_path):
    async def scenario():
        agent, _, directory, _, _ = object_agent
        agent.tools = {}
        agent._functions.clear()
        agent._load_internal_tools()
        agent.functions_default_setting["run_external_tool"] = {"wait": True, "callback": "EXCEPTION"}
        agent._skills = SkillManager(tmp_path, "default", agent.register_function, lambda _: None)
        agent._skills.initiate()

        source_name = "object_tools"
        names = {
            "get_active_object_list", "get_object_info", "get_object_method_schema",
            "get_attr", "set_attr", "renew_object", "kill_object", "kill_object_many",
        }
        assert agent.tools["object_method_executor"] == agent.object_method_executor
        assert not names & agent.tools.keys()
        assert agent._skills.skills[source_name].tools.keys() == names
        external = agent.list_external_tools()["external tools"][source_name]
        assert {tool["tool_name"] for tool in external} == names
        content = agent._skills.get_skill_content(source_name, {})
        for name in names:
            assert name in content
            schema = agent.load_external_tool(source_name, name)
            assert schema["name"] == name
            assert schema["returns"]["type"] == "object"

        manager = agent._skills.OBJECT_TOOL
        manager.set_method_catalog("demo", {Page: directory})
        first = manager.create_proxy(Page(), "demo", "create")
        second = manager.create_proxy(Page(), "demo", "create")
        other = manager.create_proxy(Page(), "demo", "other")
        host = worker_host(agent, AsyncMock())
        workers = [runtime_module.Worker(host), runtime_module.Worker(host)]
        host.workers.extend(workers)

        async def call(tool_name, **arguments):
            await asyncio.wait_for(agent.handle_response(Prompts(ToolCall(
                "run_external_tool", tool_name, {
                    "source_name": source_name, "tool_name": tool_name, "arguments": arguments,
                },
            ))), timeout=2)
            child = agent._get_task_lookup()[agent._last_call_ids[tool_name]]
            assert child.status is TaskStatus.DONE, child.exceptions
            assert child.is_wait and child.callback is CallbackMode.CALL
            return child.results["result"]

        try:
            listed = await call("get_active_object_list")
            assert listed["objects"]["demo"] == {"create": [first, second], "other": [other]}
            info = await call("get_object_info", object_id=first)
            assert info["object_class_name"] == "Page"
            method = await call("get_object_method_schema", object_id=first, method_name="title")
            assert method["schema"]["name"] == "title"
            assert (await call("get_attr", object_id=first, attribute="calls"))["value"] == 0
            assert (await call("set_attr", object_id=first, attribute="calls", value=2))["new_value"] == 2
            assert (await call("renew_object", object_id=first, new_ttl=30.0))["ttl"] == 30.0
            assert (await call("kill_object", object_id=first))["object_id"] == [first]
            assert (await call("kill_object_many", skill_name="demo", method_name="create"))["object_id"] == [second]
            assert manager.get_active_object_list()["objects"]["demo"] == {"other": [other]}

        finally:
            for worker in workers:
                await worker.kill(join=False)
                await worker.running_loop

    asyncio.run(scenario())


def test_install_skill_registers_external_tools_at_runtime(object_agent, tmp_path):
    async def scenario():
        agent, _, _, _, _ = object_agent
        agent.tools = {}
        agent._functions.clear()
        agent._load_internal_tools()
        agent.functions_default_setting["run_external_tool"] = {"wait": True, "callback": "EXCEPTION"}
        agent._skills = SkillManager(tmp_path / "agent", "default", agent.register_function, lambda _: None)
        agent._skills.initiate()

        source = agent._skills.temp_dir / "runtime_demo"
        tools = source / "tools"
        tools.mkdir(parents=True)
        (source / "SKILL.md").write_text("---\nname: runtime_demo\ndescription: Demo\n---\n# Demo\n", encoding="utf-8")
        (source / "tools.json").write_text(
            '{"blacklist": ["blocked"], "tools_setting": {"ping": {"wait": true, "callback": "CALL"}}}',
            encoding="utf-8",
        )
        (tools / "__init__.py").write_text(
            "__all__ = ['ping', 'blocked']\n"
            "def ping() -> str:\n    return 'pong'\n"
            "def blocked() -> str:\n    return 'blocked'\n"
            "def helper() -> str:\n    return 'helper'\n",
            encoding="utf-8",
        )
        host = worker_host(agent, AsyncMock())
        workers = [runtime_module.Worker(host), runtime_module.Worker(host)]
        host.workers.extend(workers)

        async def call(source_name, tool_name, **arguments):
            await asyncio.wait_for(agent.handle_response(Prompts(ToolCall(
                "run_external_tool", tool_name, {
                    "source_name": source_name, "tool_name": tool_name, "arguments": arguments,
                },
            ))), timeout=2)
            child = agent._get_task_lookup()[agent._last_call_ids[tool_name]]
            assert child.status is TaskStatus.DONE, child.exceptions
            return child.results["result"]

        try:
            assert isinstance(agent.load_external_tool("runtime_demo", "ping"), str)
            installed = await call("skill_installer", "install_skill", path="./runtime_demo")
            assert {"runtime_demo": "Demo"} in installed
            external = agent.list_external_tools()["external tools"]
            assert [tool["tool_name"] for tool in external["runtime_demo"]] == ["ping"]
            assert agent.load_external_tool("runtime_demo", "ping")["returns"] == {"type": "string"}
            assert await call("runtime_demo", "ping") == "pong"
            installer_tools = {tool["tool_name"] for tool in external["skill_installer"]}
            assert installer_tools == {
                "install_skill", "load_skill", "list_skills", "uninstall_skill", "get_skill_content", "is_skill",
            }
            assert agent._skills.tools_default_setting["skill_installer"].keys() == installer_tools

        finally:
            for worker in workers:
                await worker.kill(join=False)
                await worker.running_loop

    asyncio.run(scenario())


@pytest.mark.parametrize("async_factory", [True, False])
def test_object_goal_is_inherited_by_new_children(object_agent, tmp_path, async_factory):
    async def scenario():
        agent, manager, _, _, _ = object_agent
        agent._store = AgentStore(tmp_path)
        agent._goals = AgentGoalManager(agent._store)
        agent._persistence_lock = asyncio.Lock()
        agent._skills.skills = {}
        agent._skills.tools_default_setting = {"demo": {"open_object": {"wait": True}}}
        first_goal = await agent._goals.create_goal("父目标", "创建对象")
        other_goal = await agent._goals.create_goal("另一个目标", "创建子对象")
        directory = ObjectToolsMethods(GoalObject, {
            "make_child": GoalObject.make_child,
            "make_child_sync": GoalObject.make_child_sync,
            "return_self": GoalObject.return_self,
            "label": GoalObject.label,
        })
        directory.sub_object_methods.update({
            "make_child": [GoalObject],
            "make_child_sync": [GoalObject],
            "return_self": [GoalObject],
        })
        directory.settings.update({method: {"wait": True} for method in directory.methods})
        manager.set_method_catalog("demo", {GoalObject: directory})

        async def open_async() -> GoalObject:
            return GoalObject()

        def open_sync() -> GoalObject:
            return GoalObject()

        factory = open_async if async_factory else open_sync
        agent._functions["open_object"] = manager.register("demo", "open_object", factory, {GoalObject}, {GoalObject})

        host = worker_host(agent, AsyncMock())
        worker = runtime_module.Worker(host)
        host.workers.append(worker)
        try:
            parent = AgentTask(function={"run_external_tool": agent.run_external_tool}, call_id="factory")
            agent._task_queue.tasks[parent.id] = parent
            agent._last_call_ids[parent.call_id] = parent.id
            token = agent._task_queue.task_context.set(parent.id)
            try:
                parent_id = await asyncio.wait_for(
                    agent.run_external_tool("demo", "open_object", goal_id=first_goal), timeout=2
                )

            finally:
                agent._task_queue.task_context.reset(token)

            assert manager._get_object_proxy(parent_id).default_goal_id == first_goal
            original = agent._store.get_goal(first_goal)
            factory_task_id = original.tasks[0].task_id
            restored_queue = AgentTaskQueue(max_accomplished_task=10)
            await restored_queue.from_dict(agent._store.load_state().tasks, agent._functions)
            assert restored_queue.tasks[factory_task_id].goal_id == first_goal

            method = "make_child" if async_factory else "make_child_sync"
            result = await submit_from_parent(agent, parent_id, method, goal_id=other_goal)
            child_id = result["result"]
            assert manager._get_object_proxy(child_id).default_goal_id == other_goal
            assert manager._get_object_proxy(parent_id).default_goal_id == first_goal

            created = agent._store.get_goal(other_goal)
            creation_task = created.tasks[0]
            assert creation_task.step_id == created.steps[0].id
            assert creation_task.task_id not in agent._store.load_state().tasks["pending"]

            await agent._goals.move_on(other_goal, "使用子对象")
            result = await submit_from_parent(agent, child_id, "label")
            assert result["result"] == "example"
            used = agent._store.get_goal(other_goal)
            assert used.tasks[1].step_id == used.steps[-1].id

            reused = await submit_from_parent(agent, parent_id, "return_self", goal_id=other_goal)
            assert reused["result"] == parent_id
            assert manager._get_object_proxy(parent_id).default_goal_id == first_goal

            await agent._goals.set_goal_status(other_goal, "DONE")
            result = await submit_from_parent(agent, child_id, "label")
            assert result["result"] == "example"
            assert len(agent._store.get_goal(other_goal).tasks) == 3
            with pytest.raises(ValueError, match="已结束"):
                await submit_from_parent(agent, child_id, "label", goal_id=other_goal)

        finally:
            await worker.kill(join=False)
            await worker.running_loop

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["NEVER", "CALL", "EXCEPTION", "ALWAYS"])
@pytest.mark.parametrize("wait", [False, True])
def test_executor_creates_configured_child_task(object_agent, mode, wait):
    async def scenario():
        agent, _, directory, _, object_id = object_agent
        directory.settings["title"] = {"wait": wait, "callback": mode}
        submission = asyncio.create_task(submit_from_parent(agent, object_id))
        await asyncio.sleep(0)
        child_id = agent._last_call_ids["call-1"]
        child = agent._task_queue.tasks[child_id]
        assert child.is_wait is wait
        assert child.callback is CallbackMode(mode)
        assert child.retry_limit == 1
        assert child.call_id == "call-1"
        assert not submission.done() if wait else submission.done()
        if wait:
            child.results["result"] = {"completed": True}
            child.set_done()
            assert await submission == {"completed": True}

        else:
            assert child.id in await submission

    asyncio.run(scenario())


@pytest.mark.parametrize("object_id", [None, "missing-object"])
def test_object_call_defaults_are_local_to_child_task(object_agent, object_id):
    async def scenario():
        agent, _, _, _, managed_id = object_agent
        await submit_from_parent(agent, object_id or managed_id)
        child = agent._task_queue.tasks[agent._last_call_ids["call-1"]]
        assert not child.is_wait
        assert child.callback is CallbackMode.CALL
        assert child.retry_limit == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("method", ["title", "fail", "sync_title"])
def test_existing_handle_response_runs_parent_and_child_without_special_dispatch(object_agent, wait, method):
    async def scenario():
        agent, manager, directory, page, object_id = object_agent
        schema = manager.get_object_method_schema(object_id, method)
        directory.settings[method] = {"wait": wait, "callback": "CALL"}
        agent.add_task = AsyncMock(wraps=agent.add_task)
        host = worker_host(agent, AsyncMock())
        workers = [runtime_module.Worker(host), runtime_module.Worker(host)]
        host.workers.extend(workers)
        try:
            await asyncio.wait_for(agent.handle_response(Prompts(ToolCall(
                "object_method_executor", "call-1", {
                    "object_id": object_id, "method_name": method, "arguments": {},
                },
            ))), timeout=1)
            child = agent._get_task_lookup()[agent._last_call_ids["call-1"]]
            await asyncio.wait_for(child.event.wait(), timeout=1)
            tasks = list(agent._get_task_lookup().values())
            parent = next(task for task in tasks if task.id != child.id)
            assert len(tasks) == 2
            assert parent.is_wait is True
            assert parent.status is TaskStatus.DONE
            expected = {"title": "example", "fail": None, "sync_title": "sync example"}
            assert child.results["result"]["result"] == expected[method]
            assert child.status is (TaskStatus.EXCEPTION if method == "fail" else TaskStatus.DONE)
            audit_name = f"object:demo.Page.{method}"
            task_record = child.to_dict()
            assert task_record["function"] == audit_name
            assert task_record["data"]["object_class_key"] == schema["object_class_key"]
            assert task_record["data"]["source_skill_name"] == schema["source_skill_name"]
            assert child.results["result"]["object_class_key"] == schema["object_class_key"]
            assert child.to_llm()["tool_name"] == audit_name
            assert audit_name not in agent._functions
            assert inspect.iscoroutinefunction(child.function[audit_name]) == (method != "sync_title")
            assert child.attempt == 1
            assert page.calls == 1
            agent.add_task.assert_awaited_once()
            assert agent.add_task.await_args.kwargs["wait"] is True

        finally:
            for worker in workers:
                await worker.kill(join=False)
                await worker.running_loop

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["NEVER", "CALL", "EXCEPTION", "ALWAYS"])
@pytest.mark.parametrize("fail", [False, True])
def test_runtime_handles_child_result_and_callback(object_agent, mode, fail):
    async def scenario():
        agent, manager, directory, page, object_id = object_agent
        method = "fail" if fail else "title"
        directory.settings[method] = {"wait": True, "callback": mode}
        callback = AsyncMock()
        host = worker_host(agent, callback)
        worker = runtime_module.Worker(host)
        host.workers.append(worker)
        try:
            result = await asyncio.wait_for(submit_from_parent(agent, object_id, method), timeout=1)
            child = agent._get_task_lookup()[agent._last_call_ids["call-1"]]
            await asyncio.sleep(0)
            assert page.calls == 1
            assert child.attempt == 1
            assert child.status is (TaskStatus.EXCEPTION if fail else TaskStatus.DONE)
            assert result is child.results["result"]
            assert result["object_id"] == object_id
            assert bool(result["exceptions"]) is fail
            assert result["result"] == (None if fail else "example")
            expected = {"call_from": child.id}
            if mode == "CALL":
                expected.update(run=True, call_only=True)

            else:
                expected["run"] = mode == "ALWAYS" or (mode == "EXCEPTION" and fail)

            callback.assert_awaited_once_with(**expected)
            tool_response = list(agent.get_tool_call_result())[0].response
            if fail:
                assert "page failed" in str(tool_response)

            else:
                assert tool_response == result
            assert manager._hook_objects[object_id]._hook_object is page

        finally:
            await worker.kill(join=False)
            await worker.running_loop

    asyncio.run(scenario())


def test_queued_object_call_rejects_a_reclaimed_instance(object_agent):
    async def scenario():
        agent, manager, _, page, object_id = object_agent
        await submit_from_parent(agent, object_id)
        child = agent._task_queue.tasks[agent._last_call_ids["call-1"]]
        await manager.kill_object(object_id)
        with pytest.raises(ObjectToolError):
            await next(iter(child.function.values()))(**child.input_params)

        assert page.calls == 0

    asyncio.run(scenario())


def test_finished_child_does_not_keep_instance_alive(object_agent):
    async def scenario():
        agent, manager, _, _, _ = object_agent
        page = Page()
        reference = weakref.ref(page)
        object_id = manager.create_proxy(page, "demo", "create")
        await submit_from_parent(agent, object_id)
        child = agent._task_queue.tasks[agent._last_call_ids["call-1"]]
        del page
        await next(iter(child.function.values()))(**child.input_params)
        await manager.kill_object(object_id)
        gc.collect()
        assert reference() is None

    asyncio.run(scenario())


def test_object_reclaim_closes_sync_and_expired_async_resources(object_agent):
    async def scenario():
        _, manager, _, _, _ = object_agent
        owner_thread = threading.get_ident()
        sync_threads = []
        finished = asyncio.Event()

        class SyncResource:
            def close(self):
                sync_threads.append(threading.get_ident())

        class AsyncResource:
            async def close(self):
                assert self_id not in manager._hook_objects
                finished.set()

        sync_id = manager.create_proxy(SyncResource(), "demo", "sync_resource")
        await manager.kill_object(sync_id)
        await manager.kill_object(sync_id)
        assert len(sync_threads) == 1 and sync_threads[0] != owner_thread

        self_id = manager.create_proxy(AsyncResource(), "demo", "async_resource")
        proxy = manager._get_object_proxy(self_id)
        proxy.renew(0)
        assert proxy.object is None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(object_module.time, "time", lambda: 10**12)
            manager._drain_expired_object()

        await asyncio.wait_for(finished.wait(), 1)

    asyncio.run(scenario())


def test_sync_result_after_timeout_does_not_create_proxy(object_agent, monkeypatch):
    async def scenario():
        agent, manager, directory, _, object_id = object_agent
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def make_page(self) -> Page:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(2)
            return Page()

        monkeypatch.setattr(Page, "make_page", make_page, raising=False)
        directory.methods["make_page"] = make_page
        directory.sub_object_methods["make_page"] = [Page]
        await submit_from_parent(agent, object_id, "make_page")
        child = agent._task_queue.tasks[agent._last_call_ids["call-1"]]
        child.set_running()
        wrapper = next(iter(child.function.values()))
        execution = asyncio.create_task(asyncio.to_thread(wrapper))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            child.set_timeout(True)
        finally:
            release.set()

        await asyncio.wait_for(execution, timeout=1)
        assert list(manager._hook_objects) == [object_id]
        assert child.results == {}

    asyncio.run(scenario())


def test_skill_loads_aliased_object_method_settings(tmp_path):
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "session.py").write_text(
        "class Session:\n"
        "    def title(self) -> str:\n"
        "        return 'example'\n",
        encoding="utf-8",
    )
    (tools_dir / "__init__.py").write_text(
        "from .session import Session\n"
        "def create() -> Session:\n"
        "    return Session()\n",
        encoding="utf-8",
    )
    (tmp_path / "tools.json").write_text(json.dumps({
        "objects": {"Browser": "session:Session"},
        "tools_setting": {
            "create": {"callback": "ALWAYS"},
            "Browser.title": {"wait": True, "callback": "EXCEPTION"},
        },
    }), encoding="utf-8")
    skill = SKILL(name="dispatch_demo", description="demo", root=tmp_path)
    skills = SkillManager(tmp_path, "default", lambda **kwargs: None, lambda _: None)
    skills._load_skill_addition_tools(skill)
    assert skills.tools_default_setting[skill.name]["create"] == {"callback": "ALWAYS"}
    assert next(iter(skill.classes.values())).settings["title"] == {"wait": True, "callback": "EXCEPTION"}
