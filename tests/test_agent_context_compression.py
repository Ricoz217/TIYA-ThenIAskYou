import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from TIYA.LLM_connect import (
    Chat, ChatConfig, Context, ContextOverflowError, ImagePrompt, Prompts, SystemPrompt, TextPrompt, ToolCall, ToolResponse,
)
from TIYA.agent import agent_context_compression as compression
from TIYA.agent import agent as agent_module
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_structure import AgentContext, AgentHistory, AgentHistoryManager, HistoryType
from TIYA.agent_tools.acm.tools.agent_acm import AgentACM
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager


def test_base_agent_overflow_installs_new_context_and_keeps_first_request(tmp_path, monkeypatch):
    async def run():
        agent = BaseAgent.__new__(BaseAgent)
        agent._context = AgentContext(2)
        old = agent._context.current_window
        old.append(SystemPrompt("baseline"))
        previous_summary = {"summary": "上一批独立摘要", "working_on": "", "major_tasks": []}
        agent.control = Chat(max_context=8192)
        agent.control.replace_context(old)
        agent._history = AgentHistoryManager(50)
        agent._history.compress_context({"session_id": old.session_id, "summary": previous_summary})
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
        agent.system_prefix_prompt = AsyncMock(return_value=None)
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
        assert "## 未完成的目标\n\n可调用 `get_goal` 获取具体目标信息" in text
        assert agent._context.current_window is await agent.control.get_context()
        assert agent._context.current_window is not old
        assert previous_summary["summary"] in text
        assert list(agent._context.window_history.values()) == [old]
        marker = next(event for event in reversed(agent._history.history) if event.event_type is HistoryType.COMP_CONTEXT)
        assert marker.event_data["session_id"] == agent._context.current_window.session_id
        assert marker.event_data["first_prompt_id"] == calls[1].prompts[0].id
        assert marker.event_data["summary"] == previous_summary
        assert marker.event_data["pin_content"]["skill_content"]["basic_ops"]
        assert not calls[1].prompts[0].native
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
        valid = {
            "summary": "已确认权限修复",
            "working_on": "接下来验证上传权限",
            "major_tasks": ["task-1"],
        }
        prompt_file = compression.PROMPTS_DIR / "base_summary_context_system" / "compress_context.md"
        outputs = iter([
            "无格式的任意输出",
            json.dumps({**valid, "working_on": []}, ensure_ascii=False),
            json.dumps(valid, ensure_ascii=False),
        ])

        class SummaryChat:
            def __init__(self, *, config, context):
                assert config.max_context == 4096
                assert config.model_params == expected_model_params

            def replace_context(self, context):
                assert context.system.text == prompt_file.read_text(encoding="utf-8").strip()
                assert not context.tools

            async def ask(self, prompt, *, timeout):
                payload = json.loads(prompt.text)
                assert payload == {"previous_summary": None, "current_history": [str(new_prompt)]}
                assert "已经完成的排查对话" not in prompt.text
                assert "回滚掉的对话" not in prompt.text
                assert "上传权限已恢复" not in prompt.text
                return Prompts(TextPrompt("assistant", next(outputs)))

            async def close(self):
                pass

        control = Chat(max_context=4096, model_params={"max_tokens": 2048, "reasoning_effort": "high"})
        expected_model_params = control.config.model_params.copy()
        monkeypatch.setattr(compression, "Chat", SummaryChat)
        incoming = TextPrompt("user", "这是本轮尚未提交的消息", create_time="500")
        following = TextPrompt("user", "这是本轮第二段消息", create_time="501")
        image = ImagePrompt("user", name="截图", hash_name="demo-image")
        image.time = "502"
        event_data = {}
        context, first_prompt = await compression.compress(
            source, tuple(history.history), goals, control.config,
            event_data=event_data,
            pin="固定提示", acm="协作约定",
            new_prompt=Prompts(
                ToolResponse("read_file", "old-call", "完整工具载荷", create_time="499"),
                incoming, following, image,
            ),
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
        assert "## 未完成/正在进行的任务\n\n```text\n接下来验证上传权限\n```" in text
        assert "## 过往上下文总结(部分)\n\n```text\n已确认权限修复\n```" in text
        assert "## 需要关注的工具任务\n\n可调用 `get_task_info` 获取具体任务信息" in text
        assert '```json\n[\n  "task-1"\n]\n```' in text
        assert "无格式的任意输出" not in text
        assert "协作约定" in text
        assert event_data["session_id"] == context.session_id
        assert event_data["summary"] == valid
        assert not merged.native
        assert control.config.model_params == expected_model_params
        assert text.startswith("**上下文已压缩，以下是系统自动生成的总结**\n")
        assert text.index("## 保留的固定说明") < text.index("## 已结束的目标")
        assert text.index("# ACM") < text.index("**系统自动生成的压缩信息结束，以下是新的输入**")
        assert text.endswith(incoming.text + "\n\n" + following.text)
        assert "完整工具载荷" in text

        assert "完整工具载荷" not in json.dumps(event_data, ensure_ascii=False)
        merged.text = ""
        context.append(first_prompt)
        history.compress_context(event_data)
        history.user_ask(first_prompt.to_dict())
        store = AgentStore(tmp_path)
        store.save_state(AgentSnapshot(
            tasks={"pending": {}, "accomplished": {}},
            events=[event.to_dict() for event in history.history],
            context=context.to_dict(),
        ))
        snapshot = AgentStore(tmp_path).load_state()
        context = Context.from_dict(snapshot.context, {})
        restored_events = [AgentHistory.from_dict(event) for event in snapshot.events]
        lines = compression._dialog_lines(
            context, restored_events, restored_events[-1:], {}, previous=restored_events[-2].event_data,
        )
        assert [line.time for line in lines] == [499, 500, 501, 502]
        tool, *texts = lines
        assert isinstance(tool, compression.CompressToolLine)
        assert (tool.task_id, tool.tool_name, tool.kind) == ("old-task", "read_file", "tool_response")
        assert tool.call_id == "old-call"
        assert all(isinstance(line, compression.CompressTextLine) for line in texts)
        assert [line.prompt.text for line in texts if isinstance(line.prompt, TextPrompt)] == [
            incoming.text, following.text,
        ]
        assert any(line.prompt.id == image.id for line in texts)
        await control.close()

    asyncio.run(run())


def test_summary_timeline_uses_execution_task_and_inserts_unseen_task_events():
    message = TextPrompt("user", "排查上传", create_time="100")
    call = ToolCall("run_external_tool", "call-1", {
        "source_name": "basic_ops", "tool_name": "read_file", "arguments": {"path": "完整参数"},
    })
    call.time = "110"
    response = ToolResponse("read_file_ext", "call-1", "完整结果", create_time="140")
    middle = TextPrompt("assistant", "先看权限", create_time="125")
    source = Context(message, call, middle, response)

    def task_event(kind, time, task_id, call_id, function):
        return AgentHistory(kind, {
            "id": task_id, "call_id": call_id, "function": function,
            "status": "DONE" if kind is HistoryType.TASK_DONE else "PENDING",
        }, task_id, str(time))

    events = [
        task_event(HistoryType.TASK_DONE, 90, "older", "call-0", "read_file_ext"),
        AgentHistory(HistoryType.USER_ASK, Prompts(message).to_dict(), event_time="101"),
        AgentHistory(HistoryType.LLM_RESP, Prompts(call).to_dict(), event_time="111"),
        task_event(HistoryType.TASK_CREATE, 112, "wrapper", "call-1", "run_external_tool"),
        task_event(HistoryType.TASK_CREATE, 113, "actual", "call-1", "read_file_ext"),
        task_event(HistoryType.TASK_CREATE, 115, "unseen", "call-1", "check_upload_ext"),
        AgentHistory(HistoryType.LLM_RESP, Prompts(middle).to_dict(), event_time="127"),
        task_event(HistoryType.TASK_DONE, 130, "unseen", "call-1", "check_upload_ext"),
        task_event(HistoryType.TASK_DONE, 135, "actual", "call-1", "read_file_ext"),
        AgentHistory(HistoryType.LLM_ASK, Prompts(response).to_dict(), event_time="141"),
    ]
    lines = compression._dialog_lines(source, events, events[1:], {
        "read_file_ext": "basic_ops/read_file", "check_upload_ext": "uploads/check",
    })
    assert [line.time for line in lines] == [100, 110, 115, 125, 130, 140]
    assert lines[0].prompt is message and lines[3].prompt is middle
    tools = [line for line in lines if isinstance(line, compression.CompressToolLine)]
    assert [(line.task_id, line.kind, line.role) for line in tools] == [
        ("actual", "tool_call", "assistant"), ("unseen", "tool_call", "assistant"),
        ("unseen", "tool_response", "tool"), ("actual", "tool_response", "tool"),
    ]
    assert [(line.skill_name, line.tool_name) for line in tools] == [
        ("basic_ops", "read_file"), ("uploads", "check"), ("uploads", "check"), ("basic_ops", "read_file"),
    ]
    assert all(line.call_id == "call-1" for line in tools)
    assert all("完整参数" not in str(line) and "完整结果" not in str(line) for line in tools)


def test_summary_restores_legacy_input_spans():
    original = "请重跑验证"
    prefix = "上一轮压缩内容\n\n"
    merged = TextPrompt("user", prefix + original, create_time="100")
    merged.native[compression._FIRST_PROMPT_INPUT_SPANS] = [[len(prefix), len(merged.text)]]
    event = AgentHistory(HistoryType.USER_ASK, Prompts(merged).to_dict())

    line, = compression._dialog_lines(Context(merged), (), [event], {})

    assert isinstance(line, compression.CompressTextLine)
    assert line.prompt.text == original
    assert line.time == 100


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
                inputs.append(json.loads(prompt.text))
                summary = {"summary": "阶段摘要", "working_on": "", "major_tasks": []}
                return Prompts(TextPrompt("assistant", json.dumps(summary, ensure_ascii=False)))

            async def close(self):
                pass

        control = Chat(max_context=1536)
        monkeypatch.setattr(compression, "Chat", SummaryChat)
        _, first_prompt = await compression.compress(
            source, tuple(history.history), goals, control.config,
        )
        all_input = "\n".join(line for batch in inputs for line in batch["current_history"])
        assert len(inputs) > 1
        assert inputs[0]["previous_summary"] is None
        assert inputs[-1]["previous_summary"] == {"summary": "阶段摘要", "working_on": "", "major_tasks": []}
        fragments = [line for batch in inputs for line in batch["current_history"] if line.startswith("[user] ")]
        assert len(fragments) > 1
        assert "".join(line.split(": ", 1)[1].removesuffix("\n") for line in fragments) == prompts.prompts[0].text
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
        prior = {"summary": "已确认需要复测", "working_on": "", "major_tasks": ["task-1"]}
        event_data = {}
        history.compress_context(data={"session_id": old.session_id, "summary": prior})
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

                missing_fields = '{"summary":"应当拒绝"}'
                return Prompts(TextPrompt("assistant", missing_fields))

            async def close(self):
                pass

        monkeypatch.setattr(compression, "Chat", SummaryChat)
        context, first_prompt = await compression.compress(
            old, tuple(history.history), goals, control.config, event_data=event_data, attempts=2,
        )
        assert len(calls) == 3
        assert calls[0] != calls[1]
        assert all(json.loads(text)["previous_summary"] == prior for text in calls)
        assert context.session_id != old.session_id
        assert goal_id in str(first_prompt)
        assert old_prompt.id in [prompt.id for prompt in old]
        assert event_data["summary"] == prior

        context.append(first_prompt)
        restored = Context.from_dict(context.to_dict(), {})
        history.compress_context(event_data)
        following_event = {}
        following, _ = await compression.compress(
            restored, tuple(history.history), goals, control.config, event_data=following_event, attempts=0,
        )
        assert following_event["session_id"] == following.session_id
        assert following_event["summary"] == prior
        await control.close()

    asyncio.run(run())


def test_first_prompt_uses_empty_sections_and_keeps_image_as_new_input(tmp_path):
    image = ImagePrompt("user", name="截图", hash_name="demo-image")
    goals = AgentGoalManager(AgentStore(tmp_path))
    event_data = {}
    _, first = asyncio.run(compression.compress(
        Context(), (), goals, ChatConfig(), event_data=event_data, new_prompt=Prompts(image), attempts=0,
    ))

    assert first.prompts[-1] is image
    text = first.prompts[0].text
    assert text.startswith("**上下文已压缩，以下是系统自动生成的总结**\n")
    assert text.endswith("**系统自动生成的压缩信息结束，以下是新的输入**\n\n---")
    assert "## 未完成的目标\n\n可调用 `get_goal` 获取具体目标信息\n\n(无)" in text
    assert text.count("(无)") == 9
    assert "```" not in text
    assert not first.prompts[0].native
    assert event_data["first_prompt_inputs"] == []


def test_summary_contract_accepts_long_text_and_task_lists_and_validates_fields():
    payload = {
        "summary": "龘" * 1001,
        "working_on": "继续核对。" * 250,
        "major_tasks": [f"task-{i}" for i in range(11)],
    }
    assert compression._validate_summary(payload) == payload
    empty = {"summary": "", "working_on": "", "major_tasks": []}
    assert compression._validate_summary(empty) == empty
    blank_task_ids = {**empty, "major_tasks": ["", " "]}
    assert compression._validate_summary(blank_task_ids) == blank_task_ids
    for fields in (
        {**payload, "extra": "任意附加说明"},
        {**payload, "summary": 1001},
        {**payload, "working_on": ["继续核对"]},
        {**payload, "major_tasks": {"task-1": "查日志"}},
        {**payload, "major_tasks": [1]},
        {"summary": "", "working_on": "", "context_tasks": ["task-1"]},
    ):
        assert compression._validate_summary(fields) is None


def test_compress_includes_full_active_and_closed_goal_fields(tmp_path):
    async def run():
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        active_target = "仍需检查配置和运行结果。" * 150
        closed_result = "已完成验证并保存了结果。" * 150
        active_id = await goals.create_goal(active_target)
        closed_id = await goals.create_goal("已完成的目标")
        await goals.set_goal_status(closed_id, "DONE", closed_result)

        control = Chat(max_context=2048)
        try:
            _, first_prompt = await compression.compress(
                Context(), tuple(history.history), goals, control.config, attempts=0,
            )
        finally:
            await control.close()

        text = first_prompt.prompts[0].text
        active_json = text.split("## 未完成的目标\n\n可调用 `get_goal` 获取具体目标信息\n\n```json\n", 1)[1]
        closed_json = text.split("## 已结束的目标\n\n```json\n", 1)[1]
        active = json.JSONDecoder().raw_decode(active_json)[0]
        closed = json.JSONDecoder().raw_decode(closed_json)[0]
        assert [(goal["goal_id"], goal["target"]) for goal in active] == [(active_id, active_target)]
        assert [(goal["goal_id"], goal["result"]) for goal in closed] == [(closed_id, closed_result)]
        assert "working_on" in active[0] and "working_on" not in closed[0]

    asyncio.run(run())


def test_spine_includes_user_request_before_oldest_step_and_recent_turns_without_goals(tmp_path):
    async def run():
        history = AgentHistoryManager(50)
        goals = AgentGoalManager(AgentStore(tmp_path), history)
        for index in range(5):
            history.user_ask({"turn": index})

        start, closed = await compression._select_spine(tuple(history.history), goals, [], 3)
        assert start == 2
        assert closed == []

        early_goal = await goals.create_goal("先创建的目标", "第一步")
        waiting_turn = len(history.history)
        history.user_ask({"turn": "触发等待中的目标"})
        history.llm_ask({"turn": "用户请求后的内部调用"})
        waiting_goal = await goals.create_goal("后创建但仍在等待的目标", "等待回复")
        waiting_start = len(history.history) - 1
        await goals.set_goal_status(waiting_goal, "WAITING")
        history.user_ask({"turn": "推进另一个目标"})
        await goals.move_on(early_goal, "第二步")
        await goals.move_on(early_goal, "第三步")
        await goals.move_on(early_goal, "第四步")
        active = await goals.list_active_goals()
        window = tuple(history.history)
        start, _ = await compression._select_spine(window, goals, active, 3)
        assert start == waiting_turn
        assert window[start].event_type is HistoryType.USER_ASK
        without_user_request = window[waiting_turn + 1:]
        assert await compression._select_spine(without_user_request, goals, active, 3) == (1, [])
        assert await compression._select_spine(window[waiting_start + 1:], goals, active, 3) == (0, [])

    asyncio.run(run())
