"""收集当前窗口要保留的 SKILL 正文及调用格式。"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from TIYA.LLM_connect import Context, TextPrompt, ToolCall, ToolResponse
from TIYA.agent.agent_structure import AgentHistory, HistoryType
from TIYA.markdown_heading_tree import parse_markdown_to_nested_dict


ToolKey = tuple[str, str]
SkillReader = Callable[[str, dict], str]
ToolSchemaReader = Callable[[str, str], dict | str]
_BUILTIN_SKILLS = frozenset({"basic_ops"})
_PIN_CONTENT = "tiya_pin_content"
_PIN_ASSET = "tiya_pin_asset"
_PIN_ASSET_SPANS = "tiya_pin_asset_spans"
_PIN_SECTIONS = frozenset({"skill_content", "tool_schema", "object_tool_schema"})
_SKILL_LOADERS = frozenset({"load_skill", "get_skill_content", "load_tools_from_python_file"})
_OBJECT_SCHEMA_TOOL = ("object_tools", "get_object_method_schema")
_WRAPPERS_AND_ERRORS = frozenset({
    "run_external_tool", "object_method_executor", "create_task", "#缺失函数", "#参数错误",
})


@dataclass(frozen=True, slots=True)
class PinPolicy:
    """固定保留的 SKILL 和外部工具。"""

    keep_skills: frozenset[str] = frozenset()
    keep_tools: frozenset[ToolKey] = frozenset()


@dataclass(slots=True)
class PinContent:
    """换窗模板的数据。SKILL 正文按标题嵌套，schema 保留原始字段和类型。"""

    skill_content: dict[str, dict] = field(default_factory=dict)
    tool_schema: dict[str, dict[str, dict]] = field(default_factory=dict)
    object_tool_schema: dict[str, dict[str, dict[str, dict]]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ObjectMethod:
    skill_name: str
    class_key: str
    name: str


@dataclass(slots=True)
class _PinUsage:
    skills: set[str] = field(default_factory=set)
    tools: dict[str, set[str]] = field(default_factory=dict)
    methods: dict[str, dict[str, set[str]]] = field(default_factory=dict)

    def use_tool(self, skill_name: str, tool_name: str) -> None:
        self.skills.add(skill_name)
        self.tools.setdefault(skill_name, set()).add(tool_name)

    def use_method(self, method: _ObjectMethod) -> None:
        self.skills.add(method.skill_name)
        classes = self.methods.setdefault(method.skill_name, {})
        classes.setdefault(method.class_key, set()).add(method.name)


def collect_pin_content(
        source: Context,
        *,
        history: Sequence[AgentHistory] = (),
        previous: PinContent | None = None,
        policy: PinPolicy = PinPolicy(),
        read_skill: SkillReader | None = None,
        read_tool_schema: ToolSchemaReader | None = None,
        tool_names: Mapping[str, str] | None = None,
) -> PinContent:
    """合并已加载条目，返回独立的数据供换窗模板读取。

    保留固定项和当前窗口用过的条目。固定 SKILL 优先读取当前注册的完整正文。
    """
    content, usage = _collect(source, history, tool_names or {}, previous)
    keep_skills = _BUILTIN_SKILLS | policy.keep_skills
    if read_skill is not None:
        for skill_name in sorted(keep_skills):
            try:
                markdown = read_skill(skill_name, {})

            except KeyError:
                continue

            _add_skill(content, skill_name, markdown, whole=True)

    if read_tool_schema is not None:
        for source_name, tool_name in sorted(policy.keep_tools):
            if tool_name not in content.tool_schema.get(source_name, {}):
                _add_tool(content, source_name, tool_name, read_tool_schema(source_name, tool_name))

    retained = PinContent(skill_content={
        name: tree for name, tree in content.skill_content.items()
        if name in keep_skills or name in usage.skills
    })
    for name, tools in content.tool_schema.items():
        used_tools = usage.tools.get(name, set())
        kept = {
            tool_name: schema for tool_name, schema in tools.items()
            if name in keep_skills or tool_name in used_tools or (name, tool_name) in policy.keep_tools
        }
        if kept:
            retained.tool_schema[name] = kept

    for name, classes in content.object_tool_schema.items():
        if name in keep_skills:
            retained.object_tool_schema[name] = classes
            continue

        used_classes = usage.methods.get(name, {})
        for class_key, methods in classes.items():
            used_methods = used_classes.get(class_key, set())
            kept = {method: schema for method, schema in methods.items() if method in used_methods}
            if kept:
                retained.object_tool_schema.setdefault(name, {})[class_key] = kept

    return retained


def _collect(
        context: Context,
        history: Sequence[AgentHistory],
        tool_names: Mapping[str, str],
        previous: PinContent | None,
) -> tuple[PinContent, _PinUsage]:
    content = deepcopy(previous) if previous is not None else PinContent()
    usage = _PinUsage()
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
        if (call_id := event.event_data.get("call_id")) and (method := _task_method(event.event_data))
    }
    schema_tool_name = "/".join(_OBJECT_SCHEMA_TOOL)
    method_lookups = {
        event.event_data.get("call_id"): event.event_data.get("results", {}).get("result")
        for event in history
        if event.event_type is HistoryType.TASK_DONE
        and event.event_data.get("status") == "DONE"
        and tool_names.get(event.event_data.get("function")) == schema_tool_name
    }

    seen_calls = set()
    counted_calls = set()
    for prompt in context:
        if isinstance(prompt, TextPrompt):
            if previous is None:
                _restore_content(content, prompt)

            continue

        if not isinstance(prompt, ToolCall) or prompt.call_id in seen_calls or not isinstance(prompt.arguments, dict):
            continue

        seen_calls.add(prompt.call_id)
        response = responses.get(prompt.call_id)
        result = response.response if response is not None else None
        args = prompt.arguments
        key = _tool_key(args)
        if prompt.function_name == "load_external_tool" and key:
            _add_tool(content, *key, result)
            continue

        if prompt.function_name == "run_external_tool" and key and key[0] == "skill_installer":
            if key[1] in _SKILL_LOADERS:
                _collect_skill_load(content, key[1], args.get("arguments"), result)
                continue

        if prompt.function_name == "run_external_tool" and key == _OBJECT_SCHEMA_TOOL:
            lookup_result = result if response is not None else method_lookups.get(prompt.call_id)
            _add_method(content, args.get("arguments"), lookup_result)

        if prompt.call_id not in dispatched and (
                prompt.call_id in task_calls or response is None or response.function_name in {"#缺失函数", "#参数错误"}
        ):
            continue

        if prompt.function_name == "object_method_executor":
            method = method_calls.get(prompt.call_id)
            if method:
                usage.use_method(method)

            elif not _record_method_response(usage, args, result):
                continue

        elif prompt.function_name == "run_external_tool" and key:
            usage.use_tool(*key)

        else:
            continue

        counted_calls.add(prompt.call_id)

    for event in task_events:
        data = event.event_data
        if data.get("call_id") in counted_calls:
            continue

        if method := _task_method(data):
            usage.use_method(method)
            continue

        source, _, tool = tool_names.get(data.get("function"), "").partition("/")
        if source and tool and not (source == "skill_installer" and tool in _SKILL_LOADERS):
            usage.use_tool(source, tool)

    return content, usage


def _restore_content(content: PinContent, prompt: TextPrompt) -> None:
    snapshot = prompt.native.get(_PIN_CONTENT)
    if isinstance(snapshot, dict):
        content.skill_content.update(deepcopy(snapshot["skill_content"]))
        content.tool_schema.update(deepcopy(snapshot["tool_schema"]))
        content.object_tool_schema.update(deepcopy(snapshot["object_tool_schema"]))
        return

    # 旧窗口的 PIN 只记录了正文区间。
    key = prompt.native.get(_PIN_ASSET)
    if isinstance(key, list):
        _restore_entry(content, key, prompt.text)

    for asset, start, end in prompt.native.get(_PIN_ASSET_SPANS, ()):
        if isinstance(asset, list):
            _restore_entry(content, asset, prompt.text[start:end])


def _restore_entry(content: PinContent, key: list, text: str) -> None:
    if len(key) > 2 and text.startswith("# PIN · "):
        # 旧存档把标题也保存在区间里。现在由分组统一生成标题。
        text = text.partition("\n")[2]

    match key:
        case [str(name)] if name in _PIN_SECTIONS:
            section = _parse_schema(text)
            if section is not None:
                getattr(content, name).update(section)
        case ["skill", str(skill_name), *selection]:
            _add_skill(content, skill_name, text, whole=selection == ["{}"])
        case ["tool", str(skill_name), str(tool_name)]:
            _add_tool(content, skill_name, tool_name, _parse_schema(text))
        case ["method", str(skill_name), str(class_key), str(method_name)]:
            schema = _parse_schema(text)
            if schema is not None:
                _save_method_schema(content, _ObjectMethod(skill_name, class_key, method_name), schema)


def _parse_schema(text: str) -> dict | None:
    try:
        schema = json.loads(text.removeprefix("```json\n").removesuffix("\n```"))

    except json.JSONDecodeError:
        return None

    return schema if isinstance(schema, dict) else None


def _collect_skill_load(
        content: PinContent,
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
            _add_skill(content, skill, result, whole=not titles)

    elif operation == "load_tools_from_python_file" and isinstance(result, dict):
        groups = result.get("new tools from file")
        tools = groups.get(skill) if isinstance(groups, dict) else None
        for schema in tools if isinstance(tools, list) else ():
            if isinstance(schema, dict) and (key := _tool_key(schema)) and key[0] == skill:
                _add_tool(content, *key, schema)


def _tool_key(data: dict) -> ToolKey | None:
    source = data.get("source_name")
    tool = data.get("tool_name")
    if isinstance(source, str) and source and isinstance(tool, str) and tool:
        return source, tool

    return None


def _object_method(data: dict, method: object) -> _ObjectMethod | None:
    source = data.get("source_skill_name")
    class_key = data.get("object_class_key")
    if (
            isinstance(source, str) and source and isinstance(class_key, str) and class_key
            and isinstance(method, str) and method
    ):
        return _ObjectMethod(source, class_key, method)

    return None


def _task_method(task: dict) -> _ObjectMethod | None:
    data = task.get("data")
    function = task.get("function")
    if isinstance(data, dict) and isinstance(function, str) and function.startswith("object:"):
        return _object_method(data, data.get("method_name"))

    return None


def _record_method_response(usage: _PinUsage, args: dict, result: object) -> bool:
    object_id = args.get("object_id")
    if not object_id or not isinstance(result, dict) or result.get("object_id") != object_id:
        return False

    method = _object_method(result, args.get("method_name"))
    if method:
        usage.use_method(method)
        return True

    # 旧响应缺少完整类标识，仍可统计来源 SKILL 的使用次数。
    source = result.get("source_skill_name")
    if "object_class_key" not in result and result.get("object_class_name") and isinstance(source, str) and source:
        usage.skills.add(source)
        return True

    return False


def _add_skill(content: PinContent, skill_name: str, markdown: object, *, whole: bool) -> None:
    if not isinstance(markdown, str) or not markdown.strip() or markdown.startswith("标题树有误:"):
        return

    tree = parse_markdown_to_nested_dict(markdown)
    if tree.keys() == {"_preamble"}:
        tree["_preamble"] = markdown

    elif tree.keys() <= {skill_name, "_preamble"} and not tree.get("_preamble"):
        # SkillManager 用技能名包一层，PinContent 已经用技能名索引。
        root = tree.get(skill_name)
        if isinstance(root, dict):
            tree = root
            if tree.get("_content") == "":
                tree.pop("_content")

    if whole or skill_name not in content.skill_content:
        content.skill_content[skill_name] = tree

    else:
        _merge_skill_sections(content.skill_content[skill_name], tree)


def _merge_skill_sections(current: dict, incoming: dict) -> None:
    for title, section in incoming.items():
        if isinstance(section, dict) and isinstance(current.get(title), dict):
            _merge_skill_sections(current[title], section)

        elif section or title not in current:
            current[title] = section


def _add_tool(content: PinContent, source: str, tool: str, schema: object) -> None:
    if isinstance(schema, dict) and _tool_key(schema) == (source, tool) and isinstance(schema.get("parameters"), dict):
        content.tool_schema.setdefault(source, {})[tool] = deepcopy(schema)


def _add_method(content: PinContent, args: object, result: object) -> None:
    if not isinstance(args, dict) or not isinstance(result, dict):
        return

    object_id = args.get("object_id")
    if not object_id or result.get("object_id") != object_id:
        return

    method = _object_method(result, args.get("method_name"))
    schema = result.get("schema")
    if method is not None and isinstance(schema, dict):
        _save_method_schema(content, method, schema)


def _save_method_schema(content: PinContent, method: _ObjectMethod, schema: dict) -> None:
    if schema.get("name") != method.name or not isinstance(schema.get("parameters"), dict):
        return

    classes = content.object_tool_schema.setdefault(method.skill_name, {})
    classes.setdefault(method.class_key, {})[method.name] = deepcopy(schema)
