"""BaseAgent 换窗时组装 PIN、SPINE 和 ACM。"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict

import tiktoken

from TIYA.LLM_connect import (
    Chat, ChatConfig, Context, ContextOverflowError, Prompts,
    SystemPrompt, TextPrompt, ToolCall, ToolInput, ToolResponse, ImagePrompt
)
from TIYA.agent.agent_context_pin import PinContent, PinPolicy, SkillReader, ToolSchemaReader, collect_pin_content
from TIYA.agent.agent_prompt import AgentPrompt
from TIYA.agent.agent_structure import AgentHistory, HistoryType
from TIYA.agent_tools.acm.tools.agent_acm import _ACM_DIGEST, ACMSnapshot
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager, CLOSED_GOAL_STATUSES, GoalSummaryResult
from TIYA.config import PROMPTS_DIR
from TIYA.llm.model import Role
from TIYA.logger import get_logger
from TIYA.utils import timestamp2text


_LOG = get_logger()
_DIALOG_EVENTS = frozenset({HistoryType.USER_ASK, HistoryType.LLM_ASK, HistoryType.LLM_RESP})
_TASK_WRAPPERS = frozenset({"run_external_tool", "object_method_executor", "create_task"})
_TASK_EVENTS = frozenset({HistoryType.TASK_CREATE, HistoryType.TASK_DONE})
_CALLBACK_PREFIX = "来自任务的callback请求:  \n```json\n"
_RESET_RESULT_PREFIX = "上一窗口工具结果"
_RESET_TOOL_REFERENCE = "tiya_reset_tool_reference"
_FIRST_PROMPT_INPUTS = "tiya_first_prompt_inputs"
_FIRST_PROMPT_INPUT_SPANS = "tiya_first_prompt_input_spans"
PinBuilder = Callable[[Context, Sequence[AgentHistory], PinContent | None], PinContent]
_ToolLineKind = Literal["tool_call", "tool_response"]


@dataclass(slots=True)
class CompressTextLine:
    """历史中的普通 Prompt，发送摘要请求时才取它的文本表示。"""
    prompt: TextPrompt | ImagePrompt

    @property
    def time(self) -> float:
        return float(self.prompt.time)

    def __str__(self) -> str:
        return str(self.prompt)


@dataclass(slots=True)
class CompressToolLine:
    """只保留工具引用，支持从 Prompt 或任务事件构建。"""
    time: float
    role: Role
    kind: _ToolLineKind
    task_id: str
    call_id: str
    skill_name: str
    tool_name: str
    status: str | None = None

    def __str__(self) -> str:
        time_text = timestamp2text(self.time)
        line = (
            f"[{self.role}] {time_text}: [{self.kind}] "
            f"task_id: {self.task_id}; call_id: {self.call_id}; "
            f"skill_name: {self.skill_name}; tool_name: {self.tool_name}"
        )
        if self.status:
            line += f"; status: {self.status}"

        return line


CompressLine = CompressTextLine | CompressToolLine


class CompressSummary(TypedDict):
    summary: str
    working_on: str
    major_tasks: list[str]


class CompressContextData(TypedDict, total=False):
    session_id: str
    through_event_id: str | None
    first_prompt_id: str
    first_prompt_inputs: list[dict]
    pin_content: dict
    summary: CompressSummary | None


async def compress(
        source: Context,
        history: Sequence[AgentHistory],
        goals: AgentGoalManager,
        config: ChatConfig,
        *,
        event_data: CompressContextData | None = None,
        new_prompt: Prompts | None = None,
        detach_notice: str = "",
        call_ids: Mapping[str, str] | None = None,
        build_pin: PinBuilder | None = None,
        pin: str = "",
        pin_policy: PinPolicy | None = None,
        read_skill: SkillReader | None = None,
        read_tool_schema: ToolSchemaReader | None = None,
        acm: ACMSnapshot | str = "",
        tool_names: Mapping[str, str] | None = None,
        recent_turns: int = 3,
        timeout: float = 60,
        attempts: int = 2,
) -> tuple[Context, Prompts]:
    """返回新窗口和待提交的 Prompts，填充调用方提交换窗时使用的事件数据。"""
    window_start = 0
    previous: CompressContextData = {}
    for index in range(len(history) - 1, -1, -1):
        event = history[index]
        if event.event_type is HistoryType.COMP_CONTEXT:
            window_start = index + 1
            data = event.event_data
            if isinstance(data, dict) and data.get("session_id") == source.session_id:
                previous = data
                if "through_event_id" in data:
                    # 摘要期间发生的后台 Goal 变更仍留给下一次换窗。
                    through = data["through_event_id"]
                    window_start = next(
                        (i + 1 for i in range(index - 1, -1, -1) if history[i].id == through), 0
                    )

            break

    window = history[window_start:]
    active = await goals.list_active_goals()
    start, closed = await _select_spine(window, goals, active, recent_turns)
    limit = min((route.max_context for route in config.candidates or () if route.max_context), default=8192)
    carry = previous.get("summary") if active and start == 0 else None
    summary = carry
    if attempts > 0:
        try:
            compress_lines = _dialog_lines(source, history, window[start:], tool_names or {}, previous=previous)
            summary = await _summarize(config, compress_lines, carry, limit, timeout, attempts)

        except Exception as exc:
            _LOG.warning(f"BaseAgent 无法完成摘要，继续换窗: {type(exc).__name__}")

    pin_snapshot = previous.get("pin_content")
    previous_pin = PinContent(**pin_snapshot) if pin_snapshot is not None else None
    if build_pin is None:
        pin_content = collect_pin_content(
            source,
            history=window,
            previous=previous_pin,
            policy=pin_policy or PinPolicy(),
            read_skill=read_skill,
            read_tool_schema=read_tool_schema,
            tool_names=tool_names,
        )

    else:
        pin_content = build_pin(source, window, previous_pin)

    context = Context()
    context.append(source.system)
    context.append(source.tools)
    first_prompt, first_prompt_id, input_records = _assemble_first_prompt(
        pin_content, active, closed, summary, acm, new_prompt, call_ids or {},
        fixed_note=pin, detach_notice=detach_notice,
    )
    if event_data is not None:
        event_data.update(
            session_id=context.session_id,
            through_event_id=history[-1].id if history else None,
            first_prompt_id=first_prompt_id,
            first_prompt_inputs=input_records,
            pin_content=asdict(pin_content),
            summary=summary,
        )

    return context, first_prompt


def _assemble_first_prompt(
        pin: PinContent,
        active_goals: list[GoalSummaryResult],
        closed_goals: list[GoalSummaryResult],
        summary: CompressSummary | None,
        acm: ACMSnapshot | str,
        pending: Prompts | None,
        call_ids: Mapping[str, str],
        *,
        fixed_note: str = "",
        detach_notice: str = "",
) -> tuple[Prompts, str, list[dict]]:
    """渲染首条消息，同时返回消息 ID 和供历史事件保存的原始输入。"""
    def json_block(data: object) -> str:
        return f"```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```" if data else "(无)"

    def text_block(text: str) -> str:
        if not text.strip():
            return "(无)"

        fence = "```"
        while fence in text:
            fence += "`"

        return f"{fence}text\n{text}\n{fence}"

    closed = [{key: value for key, value in goal.items() if key != "working_on"} for goal in closed_goals]
    recap = summary or CompressSummary(summary="", working_on="", major_tasks=[])
    notes = acm.markdown.removeprefix("# ACM\n").strip("\n") if isinstance(acm, ACMSnapshot) else acm.strip()
    fixed_note_section = f"## 保留的固定说明\n\n{fixed_note}\n\n" if fixed_note else ""
    notice_section = f"\n\n{detach_notice}" if detach_notice else ""

    rest = Prompts()
    input_texts: list[str] = []
    input_records: list[dict] = []
    for prompt in pending or ():
        if isinstance(prompt, ToolResponse):
            task_id = call_ids.get(prompt.call_id, "")
            title = f"{_RESET_RESULT_PREFIX} ({prompt.function_name}, task_id={task_id or '未知'}):"
            result = json.dumps(prompt.response, ensure_ascii=False, default=str)
            input_texts.append(f"{title}\n{result}")
            input_records.append({
                "time": prompt.time,
                "tool": {"id": task_id, "call_id": prompt.call_id, "function": prompt.function_name},
            })
            continue

        if not isinstance(prompt, TextPrompt) or prompt.role != "user":
            rest.append(prompt)
            continue

        if not prompt.text:
            continue

        input_texts.append(prompt.text)
        record = prompt.to_dict()
        record.pop("native", None)
        input_records.append(record)

    new_input = "\n\n" + "\n\n".join(input_texts) if input_texts else ""
    text = f"""**上下文已压缩，以下是系统自动生成的总结**

# 保留的已加载的内容

{fixed_note_section}## 已读取的 SKILL 内容

{json_block(pin.skill_content)}

## 已读取的 Tool Schema

{json_block(pin.tool_schema)}

## 已读取的对象工具 Schema

{json_block(pin.object_tool_schema)}

---

# 上个窗口的目标任务

## 已结束的目标

{json_block(closed)}

## 未完成的目标

可调用 `get_goal` 获取具体目标信息

{json_block(active_goals)}

---

# 重要对话摘要

## 过往上下文总结(部分)

{text_block(recap["summary"])}

## 未完成/正在进行的任务

{text_block(recap["working_on"])}

## 需要关注的工具任务

可调用 `get_task_info` 获取具体任务信息

{json_block(recap["major_tasks"])}

---

# ACM

{notes or "(无)"}{notice_section}

**系统自动生成的压缩信息结束，以下是新的输入**

---{new_input}"""
    merged = TextPrompt("user", text)
    return Prompts(merged, rest), merged.id, input_records


async def _select_spine(
        window: Sequence[AgentHistory],
        goals: AgentGoalManager,
        active: list[GoalSummaryResult],
        recent_turns: int,
) -> tuple[int, list[GoalSummaryResult]]:
    created = {}
    step_starts = {}
    closes = {}
    for index, event in enumerate(window):
        if event.event_type is not HistoryType.GOAL:
            continue

        action = event.event_data["action"]
        step_id = event.event_data["step_id"]
        if action == "CREATE":
            created[event.event_id] = index

        if step_id is not None:
            step_starts[step_id] = index

        if action == "CLOSE":
            closes[event.event_id] = index

    active_ids = {goal["goal_id"] for goal in active}
    closed_ids = sorted(closes.keys() - active_ids, key=closes.__getitem__)
    details = await asyncio.gather(*(goals.get_goal(goal_id) for goal_id in [*active_ids, *closed_ids]))
    closed: list[GoalSummaryResult] = []
    start = len(window)
    for goal in details:
        goal_id = goal["goal_id"]
        if goal["status"] in CLOSED_GOAL_STATUSES:
            if goal_id in closes:
                closed.append(GoalSummaryResult(
                    goal_id=goal_id, target=goal["target"], status=goal["status"],
                    working_on=goal["working_on"], result=goal["result"],
                ))

            continue

        steps = goal["steps"]
        index = step_starts.get(steps[max(len(steps) - 2, 0)]["id"], 0) if steps else created.get(goal_id, 0)
        start = min(start, index)

    if active:
        for index in range(start - 1, -1, -1):
            if window[index].event_type is HistoryType.USER_ASK:
                return index, closed

        return start, closed

    if closed:
        return max(closes[goal["goal_id"]] for goal in closed) + 1, closed

    turns = [index for index, event in enumerate(window) if event.event_type is HistoryType.USER_ASK]
    if recent_turns > 0 and not turns:
        turns = [index for index, event in enumerate(window) if event.event_type is HistoryType.LLM_ASK]

    start = turns[-recent_turns] if len(turns) > recent_turns > 0 else 0
    return start if recent_turns > 0 else len(window), closed


def _dialog_lines(
        source: Context,
        history: Sequence[AgentHistory],
        selected: Sequence[AgentHistory],
        tool_names: Mapping[str, str],
        *,
        previous: CompressContextData | None = None,
) -> list[CompressLine]:
    """从所选历史收集 Prompt 和执行任务，按各条记录的时间排列。"""
    previous = previous or {}
    visible = {prompt.id: prompt for prompt in source if not isinstance(prompt, (SystemPrompt, ToolInput))}
    tasks: dict[str, dict] = {}
    tasks_by_call: dict[str, dict[str, dict]] = {}
    for event in history:
        task = _execution_task(event)
        if task is None:
            continue

        task_id = task["id"]
        tasks[task_id] = task
        call_id = task.get("call_id")
        if call_id:
            tasks_by_call.setdefault(call_id, {})[task_id] = task

    lines: list[CompressLine] = []
    fallback: list[CompressToolLine] = []
    seen_prompts: set[str] = set()
    seen_tasks: dict[_ToolLineKind, set[str]] = {"tool_call": set(), "tool_response": set()}

    def add_tool(line: CompressToolLine) -> None:
        if line.task_id:
            if line.task_id in seen_tasks[line.kind]:
                return

            seen_tasks[line.kind].add(line.task_id)

        lines.append(line)

    for event in selected:
        task = _execution_task(event)
        if task is not None:
            if event.event_type is HistoryType.TASK_CREATE:
                fallback.append(_task_line(task, float(event.event_time), "assistant", "tool_call", tool_names))

            else:
                fallback.append(_task_line(task, float(event.event_time), "tool", "tool_response", tool_names))

            continue

        if event.event_type not in _DIALOG_EVENTS:
            continue

        for saved in event.event_data.get("prompts", []):
            prompt = visible.get(saved["id"])
            if prompt is None or prompt.id in seen_prompts:
                continue

            seen_prompts.add(prompt.id)
            if isinstance(prompt, TextPrompt):
                if prompt.id == previous.get("first_prompt_id"):
                    messages = []
                    for record in previous.get("first_prompt_inputs", ()):
                        reference = record.get("tool")
                        if reference is None:
                            messages.append(TextPrompt.from_dict(record))
                            continue

                        task = tasks.get(reference["id"], reference)
                        if task["function"] not in _TASK_WRAPPERS:
                            fallback.append(_task_line(
                                task, float(record["time"]), "tool", "tool_response", tool_names,
                            ))

                else:
                    messages = _history_texts(prompt)

                for message in messages:
                    if not message.text and _RESET_TOOL_REFERENCE not in message.native:
                        continue

                    tool_lines = _text_tool_lines(message, event.event_type, tasks, tool_names)
                    if tool_lines is not None:
                        fallback.extend(tool_lines)

                    else:
                        lines.append(CompressTextLine(message))

            elif isinstance(prompt, (ToolCall, ToolResponse)):
                line = _prompt_tool_line(prompt, tasks_by_call.get(prompt.call_id, {}), tool_names)
                if line is not None:
                    add_tool(line)

            elif isinstance(prompt, ImagePrompt):
                lines.append(CompressTextLine(prompt))

    for line in fallback:
        add_tool(line)

    lines.sort(key=lambda line: line.time)

    return lines


def _history_texts(prompt: TextPrompt) -> list[TextPrompt]:
    records = prompt.native.get(_FIRST_PROMPT_INPUTS)
    if records is not None:
        texts = []
        for record in records:
            text = TextPrompt.from_dict(record)
            text.native = record.get("native", {}).copy()
            texts.append(text)

        return texts

    # 旧窗口只记录了原始输入的区间。
    spans = prompt.native.get(_FIRST_PROMPT_INPUT_SPANS)
    if spans is None:
        return [] if _ACM_DIGEST in prompt.native else [prompt]

    texts = []
    for span in spans:
        if isinstance(span, dict):
            start, end = span["start"], span["end"]
            text = TextPrompt(prompt.role, prompt.text[start:end], create_time=span["time"])
            if "tool" in span:
                text.native[_RESET_TOOL_REFERENCE] = span["tool"]

        else:
            # 旧窗口只保存字符区间，沿用合并消息的时间。
            start, end = span
            text = TextPrompt(prompt.role, prompt.text[start:end], create_time=prompt.time)

        texts.append(text)

    return texts


def _execution_task(event: AgentHistory) -> dict | None:
    if event.event_type not in _TASK_EVENTS:
        return None

    data = event.event_data
    if not isinstance(data, dict):
        return None

    function = data.get("function")
    task_id = data.get("id") or event.event_id
    if not task_id or not isinstance(function, str) or not function or function in _TASK_WRAPPERS:
        return None

    return data if data.get("id") else {**data, "id": task_id}


def _task_tool(task: dict, tool_names: Mapping[str, str]) -> tuple[str, str]:
    function = task["function"]
    if function.startswith("object:"):
        data = task.get("data") or {}
        if data.get("source_skill_name") and data.get("method_name"):
            return data["source_skill_name"], data["method_name"]

        skill, _, qualified_method = function.removeprefix("object:").partition(".")
        if qualified_method and not skill.startswith("obj:"):
            return skill, qualified_method.rsplit(".", 1)[-1]

    name = tool_names.get(function, function)
    source, separator, tool = name.partition("/")
    return (source, tool) if separator else ("", name)


def _task_line(
        task: dict,
        time: float,
        role: Role,
        kind: _ToolLineKind,
        tool_names: Mapping[str, str],
) -> CompressToolLine:
    skill_name, tool_name = _task_tool(task, tool_names)
    return CompressToolLine(
        time=time, role=role, kind=kind,
        task_id=task.get("id", ""), call_id=task.get("call_id") or "",
        skill_name=skill_name, tool_name=tool_name,
        status=task.get("status") if kind == "tool_response" else None,
    )


def _prompt_tool_line(
        prompt: ToolCall | ToolResponse,
        tasks: Mapping[str, dict],
        tool_names: Mapping[str, str],
) -> CompressToolLine | None:
    kind: _ToolLineKind = "tool_call" if isinstance(prompt, ToolCall) else "tool_response"
    function = prompt.function_name
    if isinstance(prompt, ToolResponse) and isinstance(prompt.response, dict):
        system = prompt.response.get("system")
        if isinstance(system, dict) and system.get("messages") == "tool尚未执行完毕":
            return None

    args = prompt.arguments if isinstance(prompt, ToolCall) and isinstance(prompt.arguments, dict) else {}
    if function == "run_external_tool":
        expected = args.get("source_name"), args.get("tool_name")
        matches = [task for task in tasks.values() if _task_tool(task, tool_names) == expected]
        if not matches:
            matches = [task for task in tasks.values() if task["function"] == expected[1]]

    elif function == "object_method_executor":
        matches = [
            task for task in tasks.values()
            if (data := (task.get("data") or {})).get("object_id") == args.get("object_id")
            and data.get("method_name") == args.get("method_name")
        ]

    else:
        matches = [task for task in tasks.values() if task["function"] == function]

    if len(matches) == 1:
        task = matches[0]

    elif len(tasks) == 1:
        task = next(iter(tasks.values()))

    elif tasks or function in _TASK_WRAPPERS:
        # 同一 call_id 下有多条执行任务时，由各自的事件补入时间线。
        return None

    else:
        task = {"function": function, "call_id": prompt.call_id}

    line = _task_line(task, float(prompt.time), prompt.role, kind, tool_names)
    if function == "run_external_tool" and not line.skill_name and args.get("source_name") and args.get("tool_name"):
        line.skill_name = args["source_name"]
        line.tool_name = args["tool_name"]

    return line


def _text_tool_lines(
        prompt: TextPrompt,
        event_type: HistoryType,
        tasks: Mapping[str, dict],
        tool_names: Mapping[str, str],
) -> list[CompressToolLine] | None:
    text = prompt.text
    time = float(prompt.time)
    if reference := prompt.native.get(_RESET_TOOL_REFERENCE):
        task = tasks.get(reference["id"], reference)
        if task["function"] in _TASK_WRAPPERS:
            return []

        return [_task_line(task, time, "tool", "tool_response", tool_names)]

    reset_prefix = f"{_RESET_RESULT_PREFIX} ("
    if text.startswith(reset_prefix):
        reference = text.partition("\n")[0].removeprefix(reset_prefix).removesuffix("):")
        function, separator, task_id = reference.rpartition(", task_id=")
        if not separator or not function or function in _TASK_WRAPPERS:
            return []

        task = tasks.get(task_id, {"id": task_id if task_id != "未知" else "", "function": function})
        return [_task_line(task, time, "tool", "tool_response", tool_names)]

    if event_type is not HistoryType.LLM_ASK or not text.startswith(_CALLBACK_PREFIX):
        return None

    payload = text[len(_CALLBACK_PREFIX):].partition("\n```")[0]
    try:
        callbacks = json.loads(payload)

    except (ValueError, RecursionError):
        return []

    lines = []
    for callback in callbacks if isinstance(callbacks, list) else ():
        if not isinstance(callback, dict):
            continue

        task_id = callback.get("task_id")
        function = callback.get("tool_name")
        if not isinstance(task_id, str) or not isinstance(function, str) or function in _TASK_WRAPPERS:
            continue

        task = tasks.get(task_id, {"id": task_id, "function": function})
        if status := callback.get("status"):
            task = {**task, "status": status}

        lines.append(_task_line(task, time, "tool", "tool_response", tool_names))

    return lines


def _token_count(text: str) -> int:
    return len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))


def _validate_summary(data: object) -> CompressSummary | None:
    """校验已解析的摘要对象，返回独立的结果字典。"""
    if not isinstance(data, dict) or data.keys() != {"summary", "working_on", "major_tasks"}:
        return None

    summary = data["summary"]
    working_on = data["working_on"]
    if not isinstance(summary, str) or not isinstance(working_on, str):
        return None

    tasks = data["major_tasks"]
    if not isinstance(tasks, list):
        return None

    if any(not isinstance(task_id, str) for task_id in tasks):
        return None

    return CompressSummary(
        summary=summary,
        working_on=working_on,
        major_tasks=tasks.copy()
    )


def _summary_input(previous: CompressSummary | None, lines: Sequence[CompressLine]) -> str:
    return json.dumps({
        "previous_summary": previous,
        "current_history": [str(line) for line in lines],
    }, ensure_ascii=False, indent=2)


def _take_batch(pending: deque[CompressLine], budget: int) -> list[CompressLine]:
    batch: list[CompressLine] = []
    while pending:
        line = pending[0]
        cost = _token_count(json.dumps(str(line), ensure_ascii=False)) + 2
        if cost <= budget:
            batch.append(pending.popleft())
            budget -= cost

        elif batch or not isinstance(line, CompressTextLine) or not isinstance(line.prompt, TextPrompt):
            break

        else:
            prompt = line.prompt
            if len(prompt.text) < 2:
                break

            # 按正文切分，子条目仍带原有的角色和时间。
            pending.popleft()
            midpoint = len(prompt.text) // 2
            right = TextPrompt(prompt.role, prompt.text[midpoint:], create_time=prompt.time)
            left = TextPrompt(prompt.role, prompt.text[:midpoint], create_time=prompt.time)
            pending.appendleft(CompressTextLine(right))
            pending.appendleft(CompressTextLine(left))

    return batch


async def _summarize(
        config: ChatConfig,
        lines: list[CompressLine],
        previous: CompressSummary | None,
        limit: int,
        timeout: float,
        attempts: int,
) -> CompressSummary | None:
    if not lines or attempts <= 0:
        return previous

    summary_prompt = AgentPrompt(
        "上下文压缩摘要",
        PROMPTS_DIR / "base_summary_context_system",
        role="system",
    )
    system_prompt = await summary_prompt.get_prompt()
    available = int(limit * 0.85) - _token_count(system_prompt) - 64
    if available <= 32:
        return previous

    config = config.copy()
    config.keep_alive = False
    config.system_prompt = None

    pending = deque(lines)
    summary = previous
    client = Chat(config=config, context=Context())
    try:
        async with asyncio.timeout(timeout):
            while pending and available > 32:
                batch = _take_batch(pending, available - _token_count(_summary_input(summary, ())))
                if not batch:
                    break

                text = _summary_input(summary, batch)
                cost = _token_count(text)
                if cost > available:
                    pending.extendleft(reversed(batch))
                    available //= 2
                    continue

                for _ in range(attempts):
                    client.replace_context(Context(SystemPrompt(system_prompt)))
                    try:
                        response = await client.ask(TextPrompt("user", text), timeout=timeout)

                    except ContextOverflowError:
                        pending.extendleft(reversed(batch))
                        available = min(available, cost) // 2
                        break

                    except Exception as exc:
                        _LOG.warning(f"BaseAgent 摘要请求失败: {type(exc).__name__}")
                        continue

                    if response and all(isinstance(prompt, TextPrompt) for prompt in response):
                        result = "\n".join(prompt.text for prompt in response).strip()
                        try:
                            validated = _validate_summary(json.loads(result))

                        except (json.JSONDecodeError, RecursionError):
                            validated = None

                        if validated is not None:
                            summary = validated
                            break

                        _LOG.warning("BaseAgent 摘要返回不符合 JSON 契约")

                else:
                    return summary

    except TimeoutError:
        _LOG.warning("BaseAgent 摘要达到换窗时限")

    finally:
        await client.close()

    return summary
