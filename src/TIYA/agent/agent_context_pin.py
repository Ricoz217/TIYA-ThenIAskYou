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
_AssetKey = tuple[Literal["skill", "tool"], str, str]
_UsageKey = tuple[str, str | None]
_BUILTIN_SKILLS = frozenset({"basic_ops"})
_PIN_ASSET = "tiya_pin_asset"
_PIN_ASSET_SPANS = "tiya_pin_asset_spans"
_SKILL_LOADERS = frozenset({"load_skill", "get_skill_content", "load_tools_from_python_file"})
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
    for (kind, name, item), prompt in assets.items():
        if name in keep_skills or (kind == "tool" and (name, item) in policy.keep_tools):
            first_prompt.append(prompt)
            continue

        usage_key = (name, None if kind == "skill" else item)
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

    def record_usage(key: ToolKey, order: int) -> None:
        for usage_key in (key, (key[0], None)):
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

        if prompt.function_name == "object_method_executor":
            object_id = args.get("object_id")
            parts = object_id.split(":", 3) if isinstance(object_id, str) else []
            if len(parts) == 4 and parts[0] == "obj":
                key = (parts[1], parts[2])

        if prompt.function_name not in {"run_external_tool", "object_method_executor"} or not key:
            continue

        if prompt.call_id not in dispatched and (
                prompt.call_id in task_calls or response is None or response.function_name in {"#缺失函数", "#参数错误"}
        ):
            continue

        record_usage(key, int(prompt.id))
        counted_calls.add(prompt.call_id)

    for event in task_events:
        data = event.event_data
        if data.get("call_id") in counted_calls:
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
    if isinstance(value, list) and len(value) == 3:
        kind, source, item = value
        if kind in ("skill", "tool") and isinstance(source, str) and isinstance(item, str):
            return kind, source, item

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


def _add_asset(assets: dict[_AssetKey, TextPrompt], key: _AssetKey, text: str) -> None:
    prompt = TextPrompt("user", text)
    # 只存来源和加载范围，正文仍由 Context 自身序列化。
    prompt.native[_PIN_ASSET] = list(key)
    assets[key] = prompt
