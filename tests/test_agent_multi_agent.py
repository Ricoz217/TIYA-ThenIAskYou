import asyncio
from threading import Event
from unittest.mock import AsyncMock

import pytest

from TIYA.LLM_connect import ImagePrompt, Prompts, TextPrompt
from TIYA.agent.agent import BaseAgent
from TIYA.config import DEFAULT_SETTING, SETTING_CFG
from TIYA.logger import get_logger


@pytest.fixture(autouse=True)
def agent_config(monkeypatch):
    monkeypatch.setitem(SETTING_CFG, "Agent", {**DEFAULT_SETTING["Agent"], "MaxWorker": 2})


async def _start_root(path):
    agent = BaseAgent("root", path)
    agent.control.ask = AsyncMock(return_value=Prompts(TextPrompt("assistant", "ready")))
    await agent.start()
    return agent


def test_run_merges_only_adjacent_opted_in_requests(tmp_path):
    async def scenario():
        root = await _start_root(tmp_path)
        requests = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def ask(prompts, *, timeout):
            requests.append(prompts)
            if len(requests) == 1:
                entered.set()
                await release.wait()

            return Prompts(TextPrompt("assistant", f"response {len(requests)}"))

        root.control.ask = ask
        image = ImagePrompt("user", hash_name="demo-image")
        try:
            first = asyncio.create_task(root.run(TextPrompt("user", "busy")))
            await asyncio.wait_for(entered.wait(), 3)
            merged_a = asyncio.create_task(root.run(Prompts(TextPrompt("user", "A"), image), merge=True))
            merged_b = asyncio.create_task(root.run(TextPrompt("user", "B"), merge=True))
            single = asyncio.create_task(root.run(TextPrompt("user", "C")))
            merged_d = asyncio.create_task(root.run(TextPrompt("user", "D"), merge=True))
            await asyncio.sleep(0)
            release.set()
            responses = await asyncio.wait_for(
                asyncio.gather(first, merged_a, merged_b, single, merged_d), 5
            )
            assert [response[-1].text for response in responses] == [
                "response 1", "response 2", "response 2", "response 3", "response 4"
            ]
            batch = requests[1].prompts
            text_a = next(i for i, item in enumerate(batch) if isinstance(item, TextPrompt) and item.text == "A")
            text_b = next(i for i, item in enumerate(batch) if isinstance(item, TextPrompt) and item.text == "B")
            assert batch[text_a + 1] is image
            assert text_b > text_a + 2
        finally:
            release.set()
            await root.shutdown()

    asyncio.run(scenario())


def test_child_initialization_and_direct_neighbour_operations(tmp_path, monkeypatch):
    async def scenario():
        root = await _start_root(tmp_path)
        await root.add_system_prompt("Inherited system instruction")
        child_asks = []
        posted = asyncio.Event()
        original_init = BaseAgent.__init__

        def init(agent, *args, **kwargs):
            original_init(agent, *args, **kwargs)

            async def ask(prompts, *, timeout):
                child_asks.append((agent.id, str(prompts)))
                posted.set()
                return Prompts(TextPrompt("assistant", "ok"))

            agent.control.ask = ask

        monkeypatch.setattr(BaseAgent, "__init__", init)
        try:
            child = await root.create_sub_agent("Whole project", goals=["Research", "Write"])
            assert child.level == "sub_agent"
            assert child.target == "Whole project"
            assert child._skills.temp_dir == root._skills.temp_dir
            assert child._skills.skills_dir == root._skills.skills_dir
            assert child._data_path == tmp_path / "sub_agent" / child.id
            assert child._logger is get_logger()
            assert child.control.config.logger is get_logger()
            assert child.control.context.system.text == root.control.context.system.text
            assert child_asks == []
            tools = child.list_external_tools()["external tools"]["multi_agent"]
            assert "create_sub_agent" not in tools

            goals = (await child._goals.list_goals())["goals"]
            await child._goals.move_on(goals[0]["goal_id"], "Read source")
            status = await root.multi_agent.get_agent_status(child.id)
            assert status["target"] == "Whole project"
            assert "Research" in status["working_on"]
            assert await root.multi_agent.send_agent_message(child.id, "Start research")
            await asyncio.wait_for(posted.wait(), 3)
            assert any("Start research" in text and "Whole project" in text for _, text in child_asks)

            posted.clear()
            leaf = await child.create_sub_agent("Outline", first_prompt="Start outline")
            await asyncio.wait_for(posted.wait(), 3)
            assert any(agent_id == leaf.id and "Start outline" in text for agent_id, text in child_asks)
            with pytest.raises(LookupError):
                await root.multi_agent.get_agent_status(leaf.id)
            with pytest.raises(LookupError):
                await child.multi_agent.close_sub_agent(root.id)
            with pytest.raises(PermissionError):
                await child.shutdown()

            await root.multi_agent.close_sub_agent(child.id)
            assert not child._data_path.exists()
            assert not leaf._data_path.exists()
        finally:
            await root.shutdown()

        assert root._store.path.exists()

    asyncio.run(scenario())




def test_child_renders_initial_prompt_at_request_time_and_retries_after_failure(tmp_path, monkeypatch):
    async def scenario():
        root = await _start_root(tmp_path)
        render = AsyncMock(side_effect=[
            Prompts(TextPrompt("user", "initial attempt")),
            Prompts(TextPrompt("user", "refreshed attempt")),
        ])
        monkeypatch.setattr(BaseAgent, "_inject_initiate_prompt", render)
        try:
            child = await root.create_sub_agent("Investigate")
            render.assert_not_awaited()

            reply = Prompts(TextPrompt("assistant", "ok"))
            child.control_retry_limit = 0
            child.control.ask = AsyncMock(side_effect=[None, reply, reply])

            assert await child.run(TextPrompt("user", "first request")) is None
            assert await child.run(TextPrompt("user", "second request")) is reply
            assert await child.run(TextPrompt("user", "third request")) is reply

            requests = [str(call.args[0]) for call in child.control.ask.await_args_list]
            assert "initial attempt" in requests[0]
            assert "refreshed attempt" in requests[1]
            assert "attempt" not in requests[2]
            assert render.await_count == 2
        finally:
            await root.shutdown()

    asyncio.run(scenario())


def test_suspended_parent_runs_new_instruction_before_background_message(tmp_path):
    async def scenario():
        root = await _start_root(tmp_path)
        try:
            child = await root.create_sub_agent("Report findings")
            requests = []
            delivered = asyncio.Event()

            async def ask(prompts, *, timeout):
                requests.append(str(prompts))
                if len(requests) == 2:
                    delivered.set()

                return Prompts(TextPrompt("assistant", "ack"))

            root.control.ask = ask
            await root.interrupt_control()
            assert await child.multi_agent.send_agent_message(root.id, "child report")
            await asyncio.sleep(0)
            assert requests == []

            await root.run(TextPrompt("user", "new instruction"))
            await asyncio.wait_for(delivered.wait(), 3)
            assert "new instruction" in requests[0]
            assert "child report" in requests[1]
        finally:
            await root.shutdown()

    asyncio.run(scenario())


def test_child_removal_waits_for_running_sync_work(tmp_path):
    async def scenario():
        root = await _start_root(tmp_path)
        child = await root.create_sub_agent("Finish local write")
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = Event()

        def write() -> str:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=4)
            (child._data_path / "worker.txt").write_text("done", encoding="utf-8")
            return "done"

        try:
            name = child.register_function(write)
            task = await child.add_task(name, name="write output")
            await asyncio.wait_for(entered.wait(), 3)
            assert (await root.multi_agent.get_agent_status(child.id))["running_tasks"][0]["task_id"] == task.id
            closing = asyncio.create_task(root.multi_agent.close_sub_agent(child.id))
            await asyncio.sleep(0)
            assert not closing.done()
            assert child._data_path.exists()
            release.set()
            await asyncio.wait_for(closing, 4)
            assert not child._data_path.exists()
            assert (await root.multi_agent.list_agent_neighbours())["children"] == []
        finally:
            release.set()
            await root.shutdown()

    asyncio.run(scenario())


def test_compression_preserves_batched_text_and_image_order():
    from TIYA.agent.agent_context_compression import _assemble_first_prompt
    from TIYA.agent.agent_context_pin import PinContent

    a = TextPrompt("user", "A")
    b = TextPrompt("user", "B")
    image_a = ImagePrompt("user", hash_name="a")
    image_b = ImagePrompt("user", hash_name="b")
    pending = Prompts(a, image_a, b, image_b)
    first, _, records = _assemble_first_prompt(
        PinContent(), [], [], None, "", pending, {}, preserve_input_order=True,
    )
    assert first.prompts[1:] == [a, image_a, b, image_b]
    assert [record["id"] for record in records] == [a.id, b.id]

