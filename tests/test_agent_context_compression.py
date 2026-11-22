import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from TIYA.LLM_connect import (
    Chat, Context, ContextOverflowError, ImagePrompt, Prompts, SystemPrompt, TextPrompt, ToolCall, ToolResponse,
)
from TIYA.agent import agent_context_compression as compression
from TIYA.agent import agent as agent_module
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_store import AgentStore
from TIYA.agent.agent_structure import AgentContext, AgentHistoryManager, HistoryType
from TIYA.agent_tools.acm.tools.agent_acm import AgentACM
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager


def _first_summary(first_prompt: Prompts) -> dict:
    for prompt in first_prompt:
        if isinstance(prompt, TextPrompt) and "\n## 对话摘要\n" in prompt.text:
            return json.JSONDecoder().raw_decode(prompt.text.split("\n## 对话摘要\n", 1)[1])[0]

    raise AssertionError("first_prompt 没有对话摘要")


def test_base_agent_overflow_installs_new_context_and_keeps_first_request(tmp_path, monkeypatch):
    async def run():
        agent = BaseAgent.__new__(BaseAgent)
        agent._context = AgentContext(2)
        old = agent._context.current_window
        old.append(SystemPrompt("baseline"))
        agent.control = Chat(max_context=8192)
        agent.control.replace_context(old)
        agent._history = AgentHistoryManager(50)
        agent._goals = AgentGoalManager(AgentStore(tmp_path), agent._history)
        goal_id = await agent._goals.create_goal("验证换窗")
        agent._acm = AgentACM(tmp_path)
        await agent._acm.set_note("协作约定", "保留本轮输入")
        agent._skills = SimpleNamespace(
            skills={},
            get_skill_content=lambda name, title: f"{name} 正文",
        )
        agent._functions_source_mapping = {}
        agent._log_prefix = lambda: "test"
        agent._last_call_ids = {"call-1": "task-1"}
        agent._get_task_lookup = lambda schedule: {}
        agent.get_tool_call_result = lambda _: Prompts(ToolResponse("demo", "call-1", {"ok": True}))
        agent._logger = Mock()
        agent._update_status = Mock()
        agent._save_checkpoint_async = AsyncMock()
        agent.save_agent_async = AsyncMock()
        agent.handle_response = AsyncMock()
        agent.after_run = AsyncMock()
        agent._initiated = True
        agent._suspending = False
        agent._retry_times = 0
        agent._react_times = 0
        agent.event = asyncio.Event()
        agent.event.set()
        agent.suspend_event = asyncio.Event()
        agent._basic_ops = SimpleNamespace(peek_image_batch=lambda: (Prompts(), 0))
        agent.control_timeout = 1
        agent.control_retry_limit = 2
        image = ImagePrompt("user", name="请求附件", hash_name="demo-image")
        calls = []

        async def ask(prompts, *, timeout):
            calls.append(prompts)
            if len(calls) == 1:
                raise ContextOverflowError("超窗")

            current = await agent.control.get_context()
            current.append(prompts)
            reply = Prompts(TextPrompt("assistant", "继续处理"))
            current.append(reply)
            return reply

        agent.control.ask = ask
        assert await agent.run(Prompts(TextPrompt("user", "本轮第一段"), TextPrompt("user", "本轮第二段"), image))
        assert len(calls) == 2
        assert isinstance(calls[0].prompts[0], ToolResponse)
        assert len(calls[1].prompts) == 2 and calls[1].prompts[-1] is image
        text = calls[1].prompts[0].text
        assert all(s in text for s in ("basic_ops 正文", "goal 正文", "acm 正文", goal_id, "保留本轮输入"))
        assert all(s in text for s in ("本轮第一段", "本轮第二段", "task-1", '"ok": true'))
        assert text.count("# ACM") == 1
        assert agent._context.current_window is await agent.control.get_context()
        assert agent._context.current_window is not old
        assert list(agent._context.window_history.values()) == [old]
        marker = next(event for event in agent._history.history if event.event_type is HistoryType.COMP_CONTEXT)
        assert marker.event_data["session_id"] == agent._context.current_window.session_id
        agent._save_checkpoint_async.assert_awaited_once()
        agent.save_agent_async.assert_awaited_once_with(save_context_history=True)

        agent.get_tool_call_result = lambda _: Prompts()
        snapshot = Mock(wraps=agent._acm.snapshot)
        monkeypatch.setattr(agent._acm, "snapshot", snapshot)
        await agent.run(TextPrompt("user", "继续"))
        assert "# ACM" not in str(calls[-1])
        updated = await agent._acm.set_note("协作约定", "复测沿用原文件")
        assert "复测沿用原文件" in updated["markdown"]
        await agent.run(TextPrompt("user", "复测"))
        assert "# ACM" not in str(calls[-1])
        snapshot.assert_not_called()
        await agent.control.close()

    monkeypatch.setattr(agent_module, "SETTING_CFG", SimpleNamespace(Agent=SimpleNamespace(
        MaxReactTimes=20, NoteReactTimes=15, AgentCompressContextTimeout=1,
    )))
    asyncio.run(run())


def test_compress_keeps_goal_facts_and_summarizes_after_the_last_close(tmp_path, monkeypatch):
    async def run():
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        source = Context(SystemPrompt("主控系统提示词"))
        old_prompt = TextPrompt("user", "已经完成的排查对话")
        source.append(old_prompt)
        history.user_ask(Prompts(old_prompt).to_dict())
        goal_id = await goals.create_goal("排查上传失败")
        await goals.set_goal_status(goal_id, "DONE", "上传权限已恢复")
        new_prompt = TextPrompt("user", "换窗后继续验证权限")
        source.append(new_prompt)
        history.user_ask(Prompts(new_prompt).to_dict())
        removed_prompt = TextPrompt("user", "回滚掉的对话")
        history.user_ask(Prompts(removed_prompt).to_dict())
        valid = {"context_summary": "", "running_task": "接下来验证上传权限", "context_tasks": {}}
        outputs = iter([
            "无格式的任意输出",
            json.dumps({**valid, "running_task": []}, ensure_ascii=False),
            json.dumps(valid, ensure_ascii=False),
        ])

        class SummaryChat:
            def __init__(self, *, config, context):
                assert config.max_context == 4096

            def replace_context(self, context):
                assert context.system.text != "主控系统提示词"
                assert not context.tools

            async def ask(self, prompt, *, timeout):
                assert str(new_prompt).removesuffix("\n") in prompt.text
                assert "已经完成的排查对话" not in prompt.text
                assert "回滚掉的对话" not in prompt.text
                assert "上传权限已恢复" not in prompt.text
                return Prompts(TextPrompt("assistant", next(outputs)))

            async def close(self):
                pass

        control = Chat(max_context=4096)
        monkeypatch.setattr(compression, "Chat", SummaryChat)
        incoming = TextPrompt("user", "这是本轮尚未提交的消息")
        following = TextPrompt("user", "这是本轮第二段消息")
        image = ImagePrompt("user", name="截图", hash_name="demo-image")
        context, first_prompt = await compression.compress(
            source, tuple(history.history), goals, control.config,
            pin="固定提示", acm="协作约定",
            new_prompt=Prompts(ToolResponse("read_file", "old-call", "完整工具载荷"), incoming, following, image),
            call_ids={"old-call": "old-task"},
            attempts=3,
        )
        assert len(first_prompt.prompts) == 2 and first_prompt.prompts[1] is image
        merged = first_prompt.prompts[0]
        assert isinstance(merged, TextPrompt) and merged.role == "user"
        text = merged.text
        assert context.session_id != source.session_id
        assert context.system.text == "主控系统提示词"
        assert "SPINE" not in str(context) and "ACM" not in str(context)
        assert goal_id in text and "上传权限已恢复" in text
        assert "接下来验证上传权限" in text
        assert "无格式的任意输出" not in text
        assert "协作约定" in text
        assert _first_summary(first_prompt) == valid
        assert text.index("# PIN") < text.index("# SPINE") < text.index("# ACM") < text.index("# 本轮输入")
        assert text.endswith(incoming.text + "\n\n" + following.text)
        assert "完整工具载荷" in text

        context.append(first_prompt)
        history.user_ask(first_prompt.to_dict())
        assert compression._dialog_lines(context, (), [history.history[-1]], {}) == [
            "上一窗口工具结果 (read_file, task_id=old-task):",
            str(TextPrompt("user", incoming.text, create_time=merged.time)).removesuffix("\n"),
            str(TextPrompt("user", following.text, create_time=merged.time)).removesuffix("\n"),
            str(image).removesuffix("\n"),
        ]
        await control.close()

    asyncio.run(run())


def test_compress_bounds_large_dialog_and_uses_the_execution_task_id(tmp_path, monkeypatch):
    async def run():
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        goal_id = await goals.create_goal("排查任务", "核对步骤")
        source = Context()
        prompts = Prompts(
            TextPrompt("user", "长内容需要分批。" * 1000),
            ToolCall("run_external_tool", "call-1", {"arguments": "大参数" * 1000}),
            ToolResponse("read_file", "call-1", "大结果" * 1000),
        )
        source.append(prompts)
        history.user_ask(prompts.to_dict())
        for task_id, name in (("wrapper", "run_external_tool"), ("execution", "read_file")):
            history.task_create({"id": task_id, "function": name, "call_id": "call-1", "status": "PENDING"})
        history.task_done({"id": "execution", "function": "read_file", "call_id": "call-1", "status": "DONE"})
        history.task_done({"id": "wrapper", "function": "run_external_tool", "call_id": "call-1", "status": "DONE"})
        callback_data = [{"task_id": "callback-id", "tool_name": "read_file", "status": "完成", "result": "回调载荷"}]
        callback = TextPrompt("user", "来自任务的callback请求:  \n```json\n" + json.dumps(callback_data) + "\n```\n提示")
        source.append(callback)
        history.llm_ask(Prompts(callback).to_dict())
        inputs = []

        class SummaryChat:
            def __init__(self, *, config, context):
                pass

            def replace_context(self, context):
                pass

            async def ask(self, prompt, *, timeout):
                inputs.append(prompt.text)
                summary = {"context_summary": "阶段摘要", "running_task": "", "context_tasks": {}}
                return Prompts(TextPrompt("assistant", json.dumps(summary, ensure_ascii=False)))

            async def close(self):
                pass

        control = Chat(max_context=1536)
        monkeypatch.setattr(compression, "Chat", SummaryChat)
        _, first_prompt = await compression.compress(source, tuple(history.history), goals, control.config)
        all_input = "\n".join(inputs)
        assert len(inputs) > 1
        assert "阶段摘要" in inputs[-1]
        assert "execution" in all_input and "DONE" in all_input
        assert "callback-id" in all_input and "回调载荷" not in all_input
        assert "wrapper" not in all_input
        assert "大参数" not in all_input and "大结果" not in all_input
        assert goal_id in str(first_prompt)
        await control.close()

    asyncio.run(run())


def test_compressor_produces_a_new_context_when_summary_fails(tmp_path, monkeypatch):
    async def run():
        control = Chat(max_context=4096)
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        old = Context()
        prior = {"context_summary": "已确认需要复测", "running_task": "", "context_tasks": {}}
        history.compress_context(data={"session_id": old.session_id, "summary": json.dumps(prior, ensure_ascii=False)})
        goal_id = await goals.create_goal("正在处理")
        old_prompt = TextPrompt("user", "旧对话需要压缩。" * 120)
        old.append(old_prompt)
        history.user_ask(Prompts(old_prompt).to_dict())
        calls = []

        class SummaryChat:
            def __init__(self, *, config, context):
                pass

            def replace_context(self, context):
                pass

            async def ask(self, prompt, *, timeout):
                calls.append(prompt.text)
                if len(calls) == 1:
                    raise ContextOverflowError("too much")

                missing_fields = '{"context_summary":"应当拒绝"}'
                return Prompts(TextPrompt("assistant", missing_fields))

            async def close(self):
                pass

        monkeypatch.setattr(compression, "Chat", SummaryChat)
        context, first_prompt = await compression.compress(
            old, tuple(history.history), goals, control.config, attempts=2,
        )
        assert len(calls) == 3
        assert calls[0] != calls[1]
        assert context.session_id != old.session_id
        assert goal_id in str(first_prompt)
        assert old_prompt.id in [prompt.id for prompt in old]
        assert _first_summary(first_prompt) == prior

        context.append(first_prompt)
        restored = Context.from_dict(context.to_dict(), {})
        history.compress_context(data={"session_id": restored.session_id})
        _, after_restart = await compression.compress(
            restored, tuple(history.history), goals, control.config, attempts=0,
        )
        assert _first_summary(after_restart) == prior
        await control.close()

    asyncio.run(run())


def test_pending_after_reset_keeps_original_input_and_delivers_tool_result_as_text():
    first = TextPrompt("user", "本轮第一段")
    last = TextPrompt("user", "本轮第二段")
    original = Prompts(ToolResponse("read_file", "abc", {"ok": True}), first, last)
    pending = compression.pending_after_reset(original, "旧工具调用已解除", {"abc": "a-task"})
    assert [prompt.id for prompt in pending][-2:] == [first.id, last.id]
    assert "a-task" in pending.prompts[1].text
    assert "ok" in pending.prompts[1].text
    assert all(isinstance(prompt, TextPrompt) for prompt in pending)


def test_summary_contract_rejects_extra_fields_and_excess_output():
    payload = {"context_summary": "已确认权限问题", "running_task": "", "context_tasks": {"task-1": "查日志"}}
    valid = json.dumps(payload, ensure_ascii=False)
    assert json.loads(compression._validate_summary(valid, 128)) == payload
    assert compression._validate_summary(valid, 4) is None
    assert compression._validate_summary(json.dumps({**payload, "extra": "任意附加说明"}), 128) is None
    assert compression._validate_summary(json.dumps({**payload, "context_tasks": {"task-1": "长" * 81}}), 128) is None


def test_spine_uses_oldest_required_step_and_recent_turns_without_goals(tmp_path):
    async def run():
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        for index in range(5):
            history.user_ask({"turn": index})

        start, closed = await compression._select_spine(tuple(history.history), goals, [], 3)
        assert start == 2
        assert closed == []

        early_goal = await goals.create_goal("先创建的目标", "第一步")
        waiting_goal = await goals.create_goal("后创建但仍在等待的目标", "等待回复")
        waiting_start = len(history.history) - 1
        await goals.set_goal_status(waiting_goal, "WAITING")
        await goals.move_on(early_goal, "第二步")
        await goals.move_on(early_goal, "第三步")
        await goals.move_on(early_goal, "第四步")
        active = await goals.list_active_goals()
        window = tuple(history.history)
        start, _ = await compression._select_spine(window, goals, active, 3)
        assert start == waiting_start
        assert window[start].event_id == waiting_goal
        assert await compression._select_spine(window[waiting_start + 1:], goals, active, 3) == (0, [])

    asyncio.run(run())
