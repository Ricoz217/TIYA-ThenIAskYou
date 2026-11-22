import asyncio
import json

from TIYA.LLM_connect import ChatConfig, Context, Prompts, SystemPrompt, TextPrompt, ToolCall, ToolInput, ToolResponse
from TIYA.agent.agent_context_compression import compress
from TIYA.agent.agent_context_pin import _PIN_ASSET_SPANS, PinContent, PinPolicy, collect_pin_content
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_structure import AgentHistory, HistoryType


def _tool(source, name):
    return {"source_name": source, "tool_name": name, "parameters": {"type": "object"}}


def _record(context, call_id, entry, arguments, result):
    context.append(Prompts(ToolCall(entry, call_id, arguments), ToolResponse(entry, call_id, result)))


def _load_skill(context, skill_name, text):
    _record(context, f"skill-{skill_name}", "run_external_tool", {
        "source_name": "skill_installer",
        "tool_name": "get_skill_content",
        "arguments": {"skill_name": skill_name, "title_tree": {}},
    }, text)


def _use(context, call_id, skill, tool):
    _record(context, call_id, "run_external_tool", {"source_name": skill, "tool_name": tool}, "result")


def _text(prompts):
    return "\n".join(prompt.text for prompt in prompts if isinstance(prompt, TextPrompt))


def _pin_block(text, title):
    section = text.split(f"## {title}\n", 1)[1].lstrip("\n")
    if section.startswith("(无)"):
        return None

    return json.loads(section.removeprefix("```json\n").split("\n```", 1)[0])


def _method_schema(object_id, class_key, description):
    return {
        "object_id": object_id,
        "object_class_key": class_key,
        "source_skill_name": "demo",
        "schema": {"name": "read", "description": description, "parameters": {"type": "object"}},
    }


def _load_method(context, call_id, object_id, schema):
    arguments = {
        "source_name": "object_tools",
        "tool_name": "get_object_method_schema",
        "arguments": {"object_id": object_id, "method_name": "read"},
    }
    if schema is None:
        context.append(ToolCall("run_external_tool", call_id, arguments))

    else:
        _record(context, call_id, "run_external_tool", arguments, schema)


def _method_task(call_id, class_key):
    return AgentHistory(HistoryType.TASK_CREATE, {
        "call_id": call_id,
        "function": "object:demo.Reader.read",
        "data": {"source_skill_name": "demo", "object_class_key": class_key, "method_name": "read"},
    })


def test_pin_collects_nested_dictionaries_and_merges_sections():
    source = Context()
    reader = "demo.primary.Reader"
    object_id = "obj:demo:create:1"
    sections = [
        ({"demo": {"指南": {"读取": {}}}}, "# demo\n\n## 指南\n说明正文\n\n### 读取\n读取正文"),
        ({"demo": {"指南": {"写入": {}}}}, "# demo\n\n## 指南\n说明正文\n\n### 写入\n写入正文"),
    ]
    for index, (selection, markdown) in enumerate(sections):
        _record(source, f"skill-{index}", "run_external_tool", {
            "source_name": "skill_installer",
            "tool_name": "get_skill_content",
            "arguments": {"skill_name": "demo", "title_tree": selection},
        }, markdown)

    schema = _tool("demo", "search")
    _record(source, "load-search", "load_external_tool", schema, schema)
    _use(source, "search", "demo", "search")
    method = _method_schema(object_id, reader, "读取对象")
    _load_method(source, "load-read", object_id, method)

    content = collect_pin_content(source, history=[_method_task("read", reader)])

    assert content.skill_content == {"demo": {"指南": {
        "_content": "说明正文",
        "读取": {"_content": "读取正文"},
        "写入": {"_content": "写入正文"},
    }}}
    assert content.tool_schema == {"demo": {"search": schema}}
    assert content.object_tool_schema == {"demo": {reader: {"read": method["schema"]}}}
    content.tool_schema["demo"]["search"]["parameters"].clear()
    assert schema["parameters"] == {"type": "object"}


def test_pin_keeps_required_docs_and_schemas_without_usage(tmp_path):
    def native_tool():
        pass

    original = Context(SystemPrompt("系统提示词原文\n"), ToolInput(native_tool))
    _load_skill(original, "cold", "低频正文")
    _record(original, "unused", "load_external_tool", _tool("cold", "unused_tool"), _tool("cold", "unused_tool"))
    _record(original, "basic", "load_external_tool", _tool("basic_ops", "read_file"), _tool("basic_ops", "read_file"))
    policy = PinPolicy(
        keep_skills=frozenset({"rules_only"}),
        keep_tools=frozenset({("external", "always_tool")}),
    )
    goals = AgentGoalManager(AgentStore(tmp_path))
    new, first_prompt = asyncio.run(compress(
        original,
        (),
        goals,
        ChatConfig(),
        pin_policy=policy,
        read_skill=lambda skill, titles: {"basic_ops": "基础操作正文", "rules_only": "纯规则正文"}[skill],
        read_tool_schema=_tool,
        attempts=0,
    ))
    assert new.session_id != original.session_id
    assert new.system.text == original.system.text
    assert [tool.function for tool in new.tools] == [native_tool]
    assert all(s in _text(first_prompt) for s in ("基础操作正文", "纯规则正文", "always_tool", "read_file"))
    assert "低频正文" not in _text(first_prompt) and "unused_tool" not in _text(first_prompt)
    assert any(isinstance(prompt, ToolCall) for prompt in original)


def test_pin_keeps_all_used_assets_without_a_budget_or_minimum_frequency():
    original = Context()
    large_doc = "detail " * 21000
    _load_skill(original, "hot", "高频正文")
    _load_skill(original, "once", large_doc)
    _load_skill(original, "cold", "从未使用")
    for source in ("hot", "once", "cold"):
        schema = _tool(source, "read")
        _record(original, f"format-{source}", "load_external_tool", schema, schema)

    _use(original, "hot1", "hot", "read")
    _use(original, "hot2", "hot", "read")
    _use(original, "once1", "once", "read")

    content = collect_pin_content(original)
    assert content.skill_content == {
        "hot": {"_preamble": "高频正文"},
        "once": {"_preamble": large_doc},
    }
    assert content.tool_schema == {
        name: {"read": _tool(name, "read")} for name in ("hot", "once")
    }


def test_pin_carries_successfully_loaded_assets_from_sqlite_history(tmp_path):
    source = Context()
    _load_skill(source, "external", "常用 SKILL 正文")
    _record(source, "loaded", "load_external_tool", _tool("external", "read"), _tool("external", "read"))
    _record(source, "failed", "load_external_tool", _tool("external", "write"), "工具不存在")
    _use(source, "first", "external", "read")
    store = AgentStore(tmp_path)
    goals = AgentGoalManager(store)
    event_data = {}
    first, first_prompt = asyncio.run(compress(source, (), goals, ChatConfig(), event_data=event_data, attempts=0))
    assert len(first_prompt.prompts) == 1
    merged = first_prompt.prompts[0]
    text = merged.text
    assert text.index("## 已读取的 SKILL 内容") < text.index("## 已读取的 Tool Schema")
    expected_skill = {"external": {"_preamble": "常用 SKILL 正文"}}
    expected_tool = {"external": {"read": _tool("external", "read")}}
    assert _pin_block(text, "已读取的 SKILL 内容") == expected_skill
    assert _pin_block(text, "已读取的 Tool Schema") == expected_tool
    assert event_data["pin_content"] == {
        "skill_content": expected_skill,
        "tool_schema": expected_tool,
        "object_tool_schema": {},
    }
    assert not merged.native
    merged.text = "换了一份模板"
    first.append(first_prompt)
    marker = AgentHistory(HistoryType.COMP_CONTEXT, event_data)
    store.save_state(AgentSnapshot(
        tasks={"pending": {}, "accomplished": {}}, events=[marker.to_dict()], context=first.to_dict(),
    ))
    snapshot = AgentStore(tmp_path).load_state()
    restored = Context.from_dict(snapshot.context, {})
    pending = ToolCall("run_external_tool", "next", {"source_name": "external", "tool_name": "read"})
    restored.append(pending)
    events = [
        AgentHistory.from_dict(snapshot.events[0]),
        AgentHistory(HistoryType.TASK_CREATE, {"call_id": "next", "function": "read_abcd"}),
    ]
    second, next_prompt = asyncio.run(compress(restored, events, goals, ChatConfig(), attempts=0))
    assert "常用 SKILL 正文" in _text(next_prompt)
    assert '"tool_name": "read"' in _text(next_prompt)
    assert "write" not in _text(next_prompt)
    second.append(next_prompt)
    unused = collect_pin_content(second)
    assert not unused.skill_content and not unused.tool_schema


def test_pin_restores_old_asset_spans():
    source = Context()
    body = '# PIN · 工具格式 external/read\n{"source_name":"external","tool_name":"read","parameters":{}}'
    archived = TextPrompt("user", f"旧窗口说明\n{body}")
    archived.native[_PIN_ASSET_SPANS] = [(["tool", "external", "read"], len("旧窗口说明\n"), len(archived.text))]
    source.append(archived)
    _use(source, "use", "external", "read")

    retained = collect_pin_content(source)
    assert retained.tool_schema == {
        "external": {"read": {"source_name": "external", "tool_name": "read", "parameters": {}}},
    }


def test_pin_retains_assets_used_by_visible_calls_and_registered_background_tasks():
    source = Context()
    _load_skill(source, "earlier", "先调用的说明")
    _load_skill(source, "background", "后调用的说明")
    _use(source, "visible", "earlier", "read")
    events = [AgentHistory(HistoryType.TASK_CREATE, {"function": "read_1234", "call_id": ""})]
    content = collect_pin_content(
        source,
        history=events,
        tool_names={"read_1234": "background/read"},
    )
    assert content.skill_content == {
        "earlier": {"_preamble": "先调用的说明"},
        "background": {"_preamble": "后调用的说明"},
    }


def test_pin_keeps_one_method_schema_for_instances_of_the_same_class(tmp_path):
    source = Context()
    first_id = "obj:demo:create:1"
    second_id = "obj:demo:other_factory:2"
    inactive_id = "obj:demo:create:3"
    reader = "demo.primary.Reader"
    _load_skill(source, "demo", "对象来源说明")
    factory = _tool("demo", "create")
    _record(source, "load-factory", "load_external_tool", factory, factory)
    _load_method(source, "first-schema", first_id, _method_schema(first_id, reader, "初次查询"))
    _load_method(source, "second-schema", second_id, _method_schema(second_id, reader, "同类的最新格式"))
    _load_method(source, "inactive-schema", inactive_id, _method_schema(inactive_id, "demo.secondary.Reader", "未使用类"))
    _record(source, "read", "object_method_executor", {
        "object_id": first_id, "method_name": "read", "arguments": {},
    }, {
        "object_id": first_id, "object_class_key": reader, "source_skill_name": "demo", "result": "ok",
    })

    event_data = {}
    context, first = asyncio.run(compress(
        source, (), AgentGoalManager(AgentStore(tmp_path)), ChatConfig(), event_data=event_data, attempts=0,
    ))
    text = _text(first)
    assert text.count("## 已读取的对象工具 Schema") == 1
    assert _pin_block(text, "已读取的对象工具 Schema") == {
        "demo": {reader: {"read": _method_schema(second_id, reader, "同类的最新格式")["schema"]}},
    }
    assert _pin_block(text, "已读取的 Tool Schema") is None
    assert "同类的最新格式" in text and "对象来源说明" in text
    assert all(value not in text for value in ("初次查询", "未使用类", first_id, second_id))

    context.append(first)
    restored = Context.from_dict(context.to_dict(), {})
    previous = PinContent(**event_data["pin_content"])
    carried = collect_pin_content(restored, history=[_method_task("background", reader)], previous=previous)
    assert carried.object_tool_schema["demo"][reader]["read"]["description"] == "同类的最新格式"
    assert not collect_pin_content(restored, previous=previous).object_tool_schema


def test_pin_recovers_method_lookup_result_from_finished_task_on_overflow():
    source = Context()
    object_id = "obj:demo:create:1"
    reader = "demo.primary.Reader"
    _load_method(source, "lookup", object_id, None)
    schema = _method_schema(object_id, reader, "查询结果尚未提交")
    lookup = AgentHistory(HistoryType.TASK_DONE, {
        "call_id": "lookup", "function": "lookup_registered", "status": "DONE",
        "results": {"result": schema},
    })
    first = collect_pin_content(
        source,
        history=[lookup, _method_task("read", reader)],
        tool_names={"lookup_registered": "object_tools/get_object_method_schema"},
    )
    assert first.object_tool_schema == {"demo": {reader: {"read": schema["schema"]}}}

    unused = collect_pin_content(
        source, history=[lookup], tool_names={"lookup_registered": "object_tools/get_object_method_schema"},
    )
    assert not unused.object_tool_schema


def test_compressor_assembles_pin_without_a_summary_model(tmp_path):
    goals = AgentGoalManager(AgentStore(tmp_path))
    context, first_prompt = asyncio.run(compress(
        Context(SystemPrompt("原系统提示词")),
        (),
        goals,
        ChatConfig(),
        pin_policy=PinPolicy(keep_skills=frozenset({"rules_only"})),
        read_skill=lambda skill, titles: skill,
        attempts=0,
    ))
    assert context.system.text == "原系统提示词"
    assert "basic_ops" in _text(first_prompt) and "rules_only" in _text(first_prompt)
