"""按当前 Context 的加载结果和调用频率组装 PIN。"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from TIYA.LLM_connect import Context, Prompts, TextPrompt, ToolCall, ToolResponse
from TIYA.agent.agent_structure import AgentHistory, HistoryType
from TIYA.llm.usage import estimate


ToolKey = tuple[str, str]
SkillReader = Callable[[str, dict], str]
ToolSchemaReader = Callable[[str, str], dict | str]
_MethodKey = tuple[str, str, str]
_AssetKey = tuple[Literal["skill", "tool"], str, str] | tuple[Literal["method"], str, str, str]
_UsageKey = ToolKey | _MethodKey | tuple[str, None]
_BUILTIN_SKILLS = frozenset({"basic_ops"})
_PIN_ASSET = "tiya_pin_asset"
_PIN_ASSET_SPANS = "tiya_pin_asset_spans"
_SKILL_LOADERS = frozenset({"load_skill", "get_skill_content", "load_tools_from_python_file"})
_OBJECT_SCHEMA_TOOL = ("object_tools", "get_object_method_schema")
_WRAPPERS_AND_ERRORS = frozenset({
    "run_external_tool", "object_method_executor", "create_task", "#缺失函数", "#参数错误",
})


@dataclass(frozen=True, slots=True)
class PinPolicy:
    """必留 SKILL、必留外部工具键和可卸载内容的 token 预算。"""

    keep_skills: frozenset[str] = frozenset()
    keep_tools: frozenset[ToolKey] = frozenset()
    optional_token_budget: int = 20480


def compose_pin(
        source: Context,
        *,
        history: Sequence[AgentHistory] = (),
        policy: PinPolicy = PinPolicy(),
        read_skill: SkillReader | None = None,
        read_tool_schema: ToolSchemaReader | None = None,
        tool_names: Mapping[str, str] | None = None,
        extra: str = "",
) -> tuple[Context, Prompts]:
    """生成新窗口和待提交的 PIN 正文。系统提示词和原生工具入口直接进入窗口。"""
    context = Context()
    context.append(source.system)
    context.append(source.tools)
    first_prompt = Prompts()
    if extra:
        first_prompt.append(TextPrompt("user", f"# PIN\n{extra}"))

    assets, usage, last_used = _collect(source, history, tool_names or {})
    keep_skills = _BUILTIN_SKILLS | policy.keep_skills
    for skill in sorted(keep_skills):
        key: _AssetKey = ("skill", skill, "{}")
        if key not in assets and read_skill is not None:
            try:
                content = read_skill(skill, {})

            except KeyError:
                continue

            _add_skill(assets, skill, "{}", content)

    if read_tool_schema is not None:
        for source_name, tool in sorted(policy.keep_tools):
            if ("tool", source_name, tool) not in assets:
                _add_tool(assets, source_name, tool, read_tool_schema(source_name, tool))

    optional: list[tuple[_UsageKey, TextPrompt]] = []
    for asset, prompt in assets.items():
        kind, name, item = asset[:3]
        if name in keep_skills or (kind == "tool" and (name, item) in policy.keep_tools):
            first_prompt.append(prompt)
            continue

        usage_key: _UsageKey
        if asset[0] == "method":
            usage_key = (name, item, asset[3])

        elif kind == "skill":
            usage_key = (name, None)

        else:
            usage_key = (name, item)

        if usage[usage_key]:
            optional.append((usage_key, prompt))

    optional.sort(key=lambda item: (usage[item[0]], last_used[item[0]]), reverse=True)
    remaining = max(policy.optional_token_budget, 0)
    for _, prompt in optional:
        if not remaining:
            break

        cost = estimate(Context(prompt))["input"]
        if cost <= remaining:
            first_prompt.append(prompt)
            remaining -= cost

    return context, first_prompt


def _collect(
        context: Context,
        history: Sequence[AgentHistory],
        tool_names: Mapping[str, str],
) -> tuple[dict[_AssetKey, TextPrompt], Counter[_UsageKey], dict[_UsageKey, int]]:
    assets: dict[_AssetKey, TextPrompt] = {}
    usage: Counter[_UsageKey] = Counter()
    last_used: dict[_UsageKey, int] = {}
    responses = {prompt.call_id: prompt for prompt in context if isinstance(prompt, ToolResponse)}
    task_events = [event for event in history if event.event_type is HistoryType.TASK_CREATE]
    task_calls = {event.event_data.get("call_id") for event in task_events}
    dispatched = {
        event.event_data.get("call_id")
        for event in task_events
        if event.event_data.get("function") not in _WRAPPERS_AND_ERRORS
    }
    method_calls = {
        call_id: method
        for event in task_events
        if (call_id := event.event_data.get("call_id")) and (method := _method_task_key(event.event_data))
    }
    schema_tool_name = "/".join(_OBJECT_SCHEMA_TOOL)
    method_lookups = {
        event.event_data.get("call_id"): event.event_data.get("results", {}).get("result")
        for event in history
        if event.event_type is HistoryType.TASK_DONE
        and event.event_data.get("status") == "DONE"
        and tool_names.get(event.event_data.get("function")) == schema_tool_name
    }

    def record_usage(key: _UsageKey, order: int) -> None:
        skill_key = (key[0], None)
        for usage_key in (key,) if key == skill_key else (key, skill_key):
            usage[usage_key] += 1
            last_used[usage_key] = max(order, last_used.get(usage_key, 0))

    seen_calls = set()
    counted_calls = set()
    for prompt in context:
        if isinstance(prompt, TextPrompt):
            _restore_assets(assets, prompt)

            continue

        if not isinstance(prompt, ToolCall) or prompt.call_id in seen_calls or not isinstance(prompt.arguments, dict):
            continue

        seen_calls.add(prompt.call_id)
        response = responses.get(prompt.call_id)
        result = response.response if response is not None else None
        args = prompt.arguments
        key = _tool_key(args)
        if prompt.function_name == "load_external_tool" and key:
            _add_tool(assets, *key, result)
            continue

        if prompt.function_name == "run_external_tool" and key and key[0] == "skill_installer":
            if key[1] in _SKILL_LOADERS:
                _collect_skill_load(assets, key[1], args.get("arguments"), result)
                continue

        if prompt.function_name == "run_external_tool" and key == _OBJECT_SCHEMA_TOOL:
            lookup_result = result if response is not None else method_lookups.get(prompt.call_id)
            _add_method(assets, args.get("arguments"), lookup_result)

        usage_key: _UsageKey | None
        if prompt.function_name == "object_method_executor":
            usage_key = method_calls.get(prompt.call_id) or _method_response_key(args, result)

        elif prompt.function_name == "run_external_tool":
            usage_key = key

        else:
            continue

        if usage_key is None:
            continue

        if prompt.call_id not in dispatched and (
                prompt.call_id in task_calls or response is None or response.function_name in {"#缺失函数", "#参数错误"}
        ):
            continue

        record_usage(usage_key, int(prompt.id))
        counted_calls.add(prompt.call_id)

    for event in task_events:
        data = event.event_data
        if data.get("call_id") in counted_calls:
            continue

        if method := _method_task_key(data):
            record_usage(method, int(event.id))
            continue

        source, _, tool = tool_names.get(data.get("function"), "").partition("/")
        if source and tool and not (source == "skill_installer" and tool in _SKILL_LOADERS):
            record_usage((source, tool), int(event.id))

    return assets, usage, last_used


def _restore_assets(assets: dict[_AssetKey, TextPrompt], prompt: TextPrompt) -> None:
    key = _asset_key(prompt.native.get(_PIN_ASSET))
    if key is not None:
        assets[key] = prompt

    for asset, start, end in prompt.native.get(_PIN_ASSET_SPANS, ()):
        key = _asset_key(asset)
        if key is not None:
            _add_asset(assets, key, prompt.text[start:end])


def _asset_key(value: object) -> _AssetKey | None:
    if isinstance(value, list):
        match value:
            case [("skill" | "tool") as kind, str(source), str(item)]:
                return kind, source, item
            case ["method", str(source), str(class_key), str(method)]:
                return "method", source, class_key, method

    return None


def _collect_skill_load(
        assets: dict[_AssetKey, TextPrompt],
        operation: str,
        args: object,
        result: object,
) -> None:
    if not isinstance(args, dict) or not isinstance(args.get("skill_name"), str):
        return

    skill = args["skill_name"]
    if operation == "get_skill_content":
        titles = args.get("title_tree")
        if isinstance(titles, dict):
            selection = json.dumps(titles, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            _add_skill(assets, skill, selection, result)

    elif operation == "load_tools_from_python_file" and isinstance(result, dict):
        groups = result.get("new tools from file")
        tools = groups.get(skill) if isinstance(groups, dict) else None
        for schema in tools if isinstance(tools, list) else ():
            if isinstance(schema, dict) and (key := _tool_key(schema)) and key[0] == skill:
                _add_tool(assets, *key, schema)


def _tool_key(data: dict) -> ToolKey | None:
    source = data.get("source_name")
    tool = data.get("tool_name")
    if isinstance(source, str) and source and isinstance(tool, str) and tool:
        return source, tool

    return None


def _method_key(data: dict, method: object) -> _MethodKey | None:
    source = data.get("source_skill_name")
    class_key = data.get("object_class_key")
    if (
            isinstance(source, str) and source and isinstance(class_key, str) and class_key
            and isinstance(method, str) and method
    ):
        return source, class_key, method

    return None


def _method_task_key(task: dict) -> _MethodKey | None:
    data = task.get("data")
    function = task.get("function")
    if isinstance(data, dict) and isinstance(function, str) and function.startswith("object:"):
        return _method_key(data, data.get("method_name"))

    return None


def _method_response_key(args: dict, result: object) -> _UsageKey | None:
    object_id = args.get("object_id")
    if not object_id or not isinstance(result, dict) or result.get("object_id") != object_id:
        return None

    # 旧响应缺少完整类标识，仍可统计来源 SKILL 的使用次数。
    source = result.get("source_skill_name")
    if "object_class_key" not in result and result.get("object_class_name") and isinstance(source, str) and source:
        return source, None

    return _method_key(result, args.get("method_name"))


def _add_skill(assets: dict[_AssetKey, TextPrompt], skill: str, selection: str, content: object) -> None:
    if not isinstance(content, str) or not content.strip() or content.startswith("标题树有误:"):
        return

    whole = ("skill", skill, "{}")
    if selection == "{}":
        for key in list(assets):
            if key[:2] == whole[:2]:
                del assets[key]

    elif whole in assets:
        return

    key = ("skill", skill, selection)
    _add_asset(assets, key, f"# PIN · SKILL {skill}\n{content}")


def _add_tool(assets: dict[_AssetKey, TextPrompt], source: str, tool: str, schema: object) -> None:
    if isinstance(schema, dict) and _tool_key(schema) == (source, tool) and isinstance(schema.get("parameters"), dict):
        text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        _add_asset(assets, ("tool", source, tool), f"# PIN · 工具格式 {source}/{tool}\n{text}")


def _add_method(assets: dict[_AssetKey, TextPrompt], args: object, result: object) -> None:
    if not isinstance(args, dict) or not isinstance(result, dict):
        return

    object_id = args.get("object_id")
    if not object_id or result.get("object_id") != object_id:
        return

    key = _method_key(result, args.get("method_name"))
    schema = result.get("schema")
    if key is None or not isinstance(schema, dict) or not isinstance(schema.get("parameters"), dict):
        return

    source, class_key, method = key
    if schema.get("name") != method:
        return

    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    title = f"# PIN · 对象方法格式 {source}/{class_key}.{method}"
    _add_asset(assets, ("method", source, class_key, method), f"{title}\n{text}")


def _add_asset(assets: dict[_AssetKey, TextPrompt], key: _AssetKey, text: str) -> None:
    prompt = TextPrompt("user", text)
    # 只存来源和加载范围，正文仍由 Context 自身序列化。
    prompt.native[_PIN_ASSET] = list(key)
    assets[key] = prompt
