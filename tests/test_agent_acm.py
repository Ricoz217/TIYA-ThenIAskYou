import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from TIYA.LLM_connect import ChatConfig, Context, Prompts, TextPrompt
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_context_compression import _dialog_lines, compress
from TIYA.agent.agent_skill import SkillManager
from TIYA.agent.agent_store import AgentStore
from TIYA.agent.agent_structure import AgentHistoryManager
from TIYA.agent_tools.acm.tools import agent_acm
from TIYA.agent_tools.acm.tools.agent_acm import AgentACM
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.config import BASE_SKILL_DIR
from TIYA.llm.tool_schema import build_tool_payloads


def test_acm_writes_readable_markdown_and_loads_manual_edits(tmp_path):
    async def run():
        manager = AgentACM(tmp_path)
        assert manager.max_tokens == 2000
        assert await manager.read_note() == "# ACM\n"
        assert not tmp_path.joinpath("acm.md").exists()
        assert (await manager.set_note("协作约定", "先核对改动。"))["changed"]
        saved = await manager.set_note("独立承诺", "收到日志后继续排查。")
        original = manager.snapshot()
        assert (
            tmp_path.joinpath("acm.md").read_text(encoding="utf-8")
            == "# ACM\n\n## 协作约定\n\n先核对改动。\n\n## 独立承诺\n\n收到日志后继续排查。\n"
        )
        assert saved == {"key": "独立承诺", "changed": True, "markdown": original.markdown}
        assert await manager.set_note("协作约定", "先核对改动。") == {
            "key": "协作约定", "changed": False, "markdown": original.markdown,
        }
        assert await manager.delete_note("未知键") == {
            "key": "未知键", "changed": False, "markdown": original.markdown,
        }
        assert manager.snapshot() == original
        assert await manager.read_note() == original.markdown
        assert (await AgentACM(tmp_path).load()) == original

        with tmp_path.joinpath("acm.md").open("a", encoding="utf-8") as file:
            file.write("\n## 人工补充\n\n复测用原文件。\n")

        restored = AgentACM(tmp_path)
        await restored.load()
        assert "人工补充" in restored.snapshot().markdown
        edited = await restored.set_note("协作约定", "先核对待改文件。")
        assert "先核对待改文件。" in edited["markdown"] and "复测用原文件。" in edited["markdown"]
        deleted = await restored.delete_note("独立承诺")
        updated = await AgentACM(tmp_path).load()
        assert deleted == {"key": "独立承诺", "changed": True, "markdown": updated.markdown}
        assert "先核对待改文件。" in updated.markdown
        assert updated.markdown.count("## 协作约定") == 1
        assert "独立承诺" not in updated.markdown
        assert "复测用原文件。" in updated.markdown
        await restored.delete_note("协作约定")
        assert (await restored.delete_note("人工补充"))["markdown"] == "# ACM\n"

    asyncio.run(run())


def test_acm_serializes_writes_and_keeps_last_snapshot_on_failure(tmp_path, monkeypatch):
    async def run():
        manager = AgentACM(tmp_path, max_tokens=250)
        await manager.load()
        results = await asyncio.gather(*(manager.set_note(f"条目 {index}", "短文本") for index in range(8)))
        assert sorted(result["markdown"].count("## 条目") for result in results) == list(range(1, 9))
        prior = manager.snapshot()
        assert prior.markdown.count("## 条目") == 8
        with pytest.raises(ValueError, match="token"):
            await manager.set_note("超限", "单条笔记有严格预算。" * 200)

        with pytest.raises(ValueError, match="标题"):
            await manager.set_note("不合法", "正文\n## 伪造条目")

        def fail_replace(source, target):
            raise OSError("写入失败")

        monkeypatch.setattr(agent_acm.os, "replace", fail_replace)
        with pytest.raises(OSError, match="写入失败"):
            await manager.delete_note("条目 0")

        with pytest.raises(OSError, match="写入失败"):
            await manager.clear_note()

        assert manager.snapshot() == prior
        assert await AgentACM(tmp_path).load() == prior
        assert list(tmp_path.iterdir()) == [tmp_path / "acm.md"]

    asyncio.run(run())


def test_acm_is_included_in_the_first_message_of_each_new_window(tmp_path):
    async def run():
        manager = AgentACM(tmp_path)
        await manager.set_note("工作约定", "旧内容")
        snapshot = manager.snapshot()
        goals = AgentGoalManager(AgentStore(tmp_path))
        context, first = await compress(
            Context(), (), goals, ChatConfig(), acm=snapshot, attempts=0,
            new_prompt=Prompts(TextPrompt("user", "本轮输入")),
        )
        assert len(first.prompts) == 1
        assert "# ACM" in str(first) and "旧内容" in str(first)
        context.append(first)
        context = Context.from_dict(context.to_dict(), {})

        await manager.set_note("工作约定", "新内容")
        event_data = {}
        context, updated = await compress(
            context, (), goals, ChatConfig(), acm=manager.snapshot(), event_data=event_data, attempts=0,
        )
        assert len(updated.prompts) == 1
        assert "新内容" in str(updated) and "旧内容" not in str(updated)
        context.append(updated)
        history = AgentHistoryManager(10)
        history.compress_context(event_data)
        history.user_ask(updated.to_dict())
        assert _dialog_lines(context, tuple(history.history), [history.history[-1]], {}, previous=event_data) == []

        await manager.set_note("独立承诺", "收到日志后复测。")
        assert await manager.clear_note() == {"changed": True, "deleted": 2, "markdown": "# ACM\n"}
        assert await manager.read_note() == "# ACM\n"
        _, empty = await compress(context, (), goals, ChatConfig(), acm=manager.snapshot(), attempts=0)
        assert len(empty.prompts) == 1 and "# ACM\n\n(无)" in str(empty)
        assert await AgentACM(tmp_path).read_note() == "# ACM\n"
        assert await manager.clear_note() == {"changed": False, "deleted": 0, "markdown": "# ACM\n"}

    asyncio.run(run())


def test_acm_is_included_in_the_startup_prompt(tmp_path):
    async def run():
        manager = AgentACM(tmp_path)
        await manager.set_note("工作约定", "先核对改动。")
        agent = BaseAgent.__new__(BaseAgent)
        agent._acm = manager
        agent._initiate_prompts = [SimpleNamespace(get_prompt=AsyncMock(return_value="初始化说明"))]
        agent._skills = SimpleNamespace(list_skills=lambda: [])

        first = await agent._inject_initiate_prompt()
        assert len(first.prompts) == 1
        assert "初始化说明" in str(first) and "先核对改动。" in str(first)
        history = AgentHistoryManager(10)
        history.llm_ask(first.to_dict())
        assert _dialog_lines(Context(first), (), tuple(history.history), {}) == []

    asyncio.run(run())


def test_bundled_acm_declares_all_tools(tmp_path):
    skills = SkillManager(tmp_path, "default", lambda *args, **kwargs: None, lambda name: None)
    skills.install_skill(str(BASE_SKILL_DIR / "acm"))
    agent = BaseAgent.__new__(BaseAgent)
    agent._data_path = tmp_path
    agent._skills = skills
    agent._task_offload = None
    agent._functions = {}
    agent._functions_source_mapping = {}
    agent._functions_name_mapping = {}
    asyncio.run(agent._load_acm_skill())
    manager = agent._acm
    assert manager is not None
    assert set(skills.tools_default_setting["acm"]) == {"set_note", "delete_note", "read_note", "clear_note"}
    assert set(skills.skills["acm"].tools) == set(skills.tools_default_setting["acm"])
    assert all(option == {"wait": True, "callback": "CALL"} for option in skills.tools_default_setting["acm"].values())
    params = build_tool_payloads(manager.set_note)["openai"]["function"]["parameters"]
    assert set(params["required"]) == {"key", "text"}
    for tool in (manager.read_note, manager.clear_note):
        params = build_tool_payloads(tool)["openai"]["function"]["parameters"]
        assert params["properties"] == {}

    for name in skills.skills["acm"].tools:
        assert isinstance(agent.load_external_tool("acm", name), dict)
