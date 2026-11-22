import asyncio

from TIYA.LLM_connect import ChatConfig, Context, Prompts, SystemPrompt, TextPrompt, ToolCall, ToolInput, ToolResponse
from TIYA.agent.agent_context_compression import compress
from TIYA.agent.agent_context_pin import PinPolicy, compose_pin
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.agent.agent_store import AgentStore
from TIYA.agent.agent_structure import AgentHistory, HistoryType
from TIYA.llm.usage import estimate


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


def test_pin_keeps_required_docs_and_schemas_without_usage():
    def native_tool():
        pass

    original = Context(SystemPrompt("系统提示词原文\n"), ToolInput(native_tool))
    _load_skill(original, "cold", "低频正文")
    _record(original, "unused", "load_external_tool", _tool("cold", "unused_tool"), _tool("cold", "unused_tool"))
    _record(original, "basic", "load_external_tool", _tool("basic_ops", "read_file"), _tool("basic_ops", "read_file"))
    policy = PinPolicy(
        keep_skills=frozenset({"rules_only"}),
        keep_tools=frozenset({("external", "always_tool")}),
        optional_token_budget=0,
    )
    new, first_prompt = compose_pin(
        original,
        policy=policy,
        read_skill=lambda skill, titles: {"basic_ops": "基础操作正文", "rules_only": "纯规则正文"}[skill],
        read_tool_schema=_tool,
    )
    assert new.session_id != original.session_id
    assert new.system.text == original.system.text
    assert [tool.function for tool in new.tools] == [native_tool]
    assert all(s in _text(first_prompt) for s in ("基础操作正文", "纯规则正文", "always_tool", "read_file"))
    assert "低频正文" not in _text(first_prompt) and "unused_tool" not in _text(first_prompt)
    assert any(isinstance(prompt, ToolCall) for prompt in original)


def test_pin_evicts_unused_content_and_keeps_the_most_used_under_budget():
    original = Context()
    _load_skill(original, "hot", "高频正文")
    _load_skill(original, "recent", "后来用过一次")
    _load_skill(original, "cold", "从未使用")
    _use(original, "hot1", "hot", "read")
    _use(original, "hot2", "hot", "read")
    _use(original, "recent1", "recent", "read")

    hot_doc = TextPrompt("user", "# PIN · SKILL hot\n高频正文")
    budget = estimate(Context(hot_doc))["input"]
    _, first_prompt = compose_pin(original, policy=PinPolicy(optional_token_budget=budget))
    assert "高频正文" in _text(first_prompt)
    assert "后来用过一次" not in _text(first_prompt)
    assert "从未使用" not in _text(first_prompt)


def test_pin_carries_successfully_loaded_assets_through_context_serialization(tmp_path):
    source = Context()
    _load_skill(source, "external", "常用 SKILL 正文")
    _record(source, "loaded", "load_external_tool", _tool("external", "read"), _tool("external", "read"))
    _record(source, "failed", "load_external_tool", _tool("external", "write"), "工具不存在")
    _use(source, "first", "external", "read")
    first, first_prompt = asyncio.run(compress(
        source, (), AgentGoalManager(AgentStore(tmp_path)), ChatConfig(), attempts=0,
    ))
    assert len(first_prompt.prompts) == 1
    first.append(first_prompt)
    restored = Context.from_dict(first.to_dict(), {})
    pending = ToolCall("run_external_tool", "next", {"source_name": "external", "tool_name": "read"})
    restored.append(pending)
    events = [
        AgentHistory(HistoryType.TASK_CREATE, {"call_id": "next", "function": "read_abcd"}),
    ]
    second, next_prompt = compose_pin(restored, history=events)
    assert "常用 SKILL 正文" in _text(next_prompt)
    assert '"tool_name":"read"' in _text(next_prompt)
    assert "write" not in _text(next_prompt)
    second.append(next_prompt)
    _, without_use = compose_pin(second)
    assert not _text(without_use)


def test_pin_counts_registered_background_tasks_and_breaks_ties_by_recency():
    source = Context()
    _load_skill(source, "earlier", "先调用的说明")
    _load_skill(source, "background", "后调用的说明")
    _use(source, "visible", "earlier", "read")
    events = [AgentHistory(HistoryType.TASK_CREATE, {"function": "read_1234", "call_id": ""})]
    latest_doc = TextPrompt("user", "# PIN · SKILL background\n后调用的说明")
    budget = estimate(Context(latest_doc))["input"]
    _, first_prompt = compose_pin(
        source,
        history=events,
        tool_names={"read_1234": "background/read"},
        policy=PinPolicy(optional_token_budget=budget),
    )
    assert "后调用的说明" in _text(first_prompt)
    assert "先调用的说明" not in _text(first_prompt)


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

    context, first = asyncio.run(compress(
        source, (), AgentGoalManager(AgentStore(tmp_path)), ChatConfig(), attempts=0,
    ))
    text = _text(first)
    assert text.count("# PIN · 对象方法格式") == 1
    assert "同类的最新格式" in text and "对象来源说明" in text
    assert all(value not in text for value in ("初次查询", "未使用类", "工具格式 demo/create", first_id, second_id))

    context.append(first)
    restored = Context.from_dict(context.to_dict(), {})
    _, carried = compose_pin(restored, history=[_method_task("background", reader)])
    assert "同类的最新格式" in _text(carried)
    assert not _text(compose_pin(restored)[1])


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
    _, first = compose_pin(
        source,
        history=[lookup, _method_task("read", reader)],
        tool_names={"lookup_registered": "object_tools/get_object_method_schema"},
    )
    assert "查询结果尚未提交" in _text(first)

    _, unused = compose_pin(
        source, history=[lookup], tool_names={"lookup_registered": "object_tools/get_object_method_schema"},
    )
    assert not _text(unused)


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
