"""按目录定位保留的 Context 条目，按需回读原文和任务记录。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import NotRequired, TypedDict

from TIYA.LLM_connect import BasePrompt, Context, SystemPrompt, ToolCall, ToolInput, ToolResponse
from TIYA.agent.agent_store import AgentStore
from TIYA.agent.agent_structure import AgentContext, AgentHistory, AgentHistoryManager, AgentTask, HistoryType
from TIYA.agent_tools.goal.tools.agent_goal import Goal
from TIYA.executor import AGENT_EXECUTOR
from TIYA.utils import timestamp2text


_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class RefoldWindow(TypedDict):
    index: int
    time: str
    window: str


class _EntryFields(TypedDict):
    id: str
    kind: str
    role: NotRequired[str]
    tool_name: NotRequired[str]
    call_id: NotRequired[str]
    goal_id: NotRequired[str]
    step_id: NotRequired[str]
    task_id: NotRequired[str]


class RefoldEntry(_EntryFields):
    time: str


class _TimedEntry(_EntryFields):
    time: float


class RefoldResult(TypedDict):
    text: str
    next_offset: int | None


_Position = tuple[float, str]


@dataclass(frozen=True, slots=True)
class _Window:
    index: int
    context: Context
    start: _Position | None
    end: _Position | None

    def contains(self, position: _Position) -> bool:
        return (self.start is None or self.start <= position) and (self.end is None or position < self.end)


class AgentRefold:
    """回读当前 Agent 已保留的数据。取回结果作为工具文本返回。"""

    def __init__(
            self,
            contexts: AgentContext,
            history: AgentHistoryManager,
            store: AgentStore,
            task_lookup: Callable[[str], AgentTask | None] | None = None,
    ):
        self._contexts = contexts
        self._history = history
        self._store = store
        self._task_lookup = task_lookup

    async def list_windows(self) -> list[RefoldWindow]:
        """
        列出仍保留的历史 Context 窗口，按归档时间从新到旧排列。
        :return: 每项包含 index（本次列表序号，从 1 开始）、time（本地归档时间，YYYY-MM-DD HH:mm:ss）和 window（稳定窗口标识）。优先用 window 继续查询。
        """
        return [
            {"index": index, "time": timestamp2text(time, _TIME_FORMAT), "window": context.session_id}
            for index, (time, context) in enumerate(_archived(self._contexts), 1)
        ]

    async def list_entries(
            self,
            window: int | str | None = None,
            goal_id: str | None = None,
            step_id: str | None = None,
            task_id: str | None = None,
            tail: int = 20,
    ) -> list[RefoldEntry]:
        """
        列出窗口内的条目目录，只返回标识、时间、类型等元数据。窗口、目标、步骤、任务四种定位方式择一使用。
        :param window: list_windows 返回的 window 标识或 index。0 表示当前窗口。
        :param goal_id: 从该 Goal 的创建事件向前列。
        :param step_id: 从该步骤的开始事件向前列。
        :param task_id: 从该工具任务的创建事件向前列。
        :param tail: 最多返回的条目数。按 ID 定位时包含锚点，结果从旧到新排列。0 返回空列表。
        :return: 条目列表，time 为本地时间（YYYY-MM-DD HH:mm:ss）。带 role 的条目 id 是可直接回读的 Prompt ID。创建锚点带关联的 goal_id、step_id 或 task_id。目标窗口或锚点已淘汰时报告不可回读。
        """
        _require_one(window, goal_id, step_id, task_id)
        if tail < 0:
            raise ValueError("tail 不能小于 0")

        events = tuple(self._history.history)
        windows = self._windows(events)
        anchors = [entry for event in events if (entry := _anchor(event)) is not None]
        endpoint = None
        if window is not None:
            selected = next(
                (item for item in windows if window in (item.index, item.context.session_id)), None,
            )

        else:
            endpoint = next((entry for entry in anchors if (
                (goal_id is not None and entry["kind"] == "GOAL_CREATE" and entry.get("goal_id") == goal_id)
                or (step_id is not None and entry.get("step_id") == step_id)
                or (task_id is not None and entry.get("task_id") == task_id)
            )), None)
            if endpoint is None:
                raise ValueError("指定的创建锚点未保留")

            selected = next((item for item in windows if item.contains(_order(endpoint))), None)

        if selected is None:
            raise ValueError("指定的窗口未保留，或锚点无法定位到保留的窗口")

        entries = [_prompt_entry(prompt) for prompt in selected.context]
        entries.extend(entry for entry in anchors if selected.contains(_order(entry)))
        entries.sort(key=_order)
        if endpoint is not None:
            entries = [entry for entry in entries if _order(entry) <= _order(endpoint)]

        if not tail:
            return []

        return [{**entry, "time": timestamp2text(entry["time"], _TIME_FORMAT)} for entry in entries[-tail:]]

    async def refold(
            self,
            prompt_id: str | None = None,
            task_id: str | None = None,
            step_id: str | None = None,
            goal_id: str | None = None,
            offset: int = 0,
            max_chars: int = 6000,
    ) -> RefoldResult:
        """
        取回仍保留的历史内容。Prompt、工具任务、步骤、目标四种 ID 择一使用。
        :param prompt_id: 目录中带 role 的条目 id，返回该 Prompt 的原始字符串表示。
        :param task_id: 取回该工具任务保存的参数、状态、结果和异常。
        :param step_id: 取回该步骤及其关联的工具任务。
        :param goal_id: 取回该 Goal、步骤及关联的工具任务。普通对话可先列目录，再按 Prompt ID 取回。
        :param offset: 从第几个字符开始，首次传 0。继续读取时传上次返回的 next_offset。
        :param max_chars: 单次最多返回的字符数，范围为 1 至 12000。
        :return: text 是历史内容，next_offset 是续读位置，读完为 null。
        """
        _require_one(prompt_id, task_id, step_id, goal_id)
        if offset < 0 or not 1 <= max_chars <= 12000:
            raise ValueError("offset 不能小于 0，max_chars 必须在 1 到 12000 之间")

        if prompt_id is not None:
            contexts = [self._contexts.current_window, *(context for _, context in _archived(self._contexts))]
            for context in contexts:
                for prompt in context:
                    if prompt.id == prompt_id:
                        return _page((str(prompt),), offset, max_chars)

            raise ValueError(f"Prompt [{prompt_id}] 未保留")

        tasks = {
            event.event_id: event.event_data
            for event in self._history.history
            if event.event_type in (HistoryType.TASK_CREATE, HistoryType.TASK_DONE)
        }
        if task_id is not None:
            record = self._task_record(task_id, tasks)
            if record is None:
                raise ValueError(f"任务 [{task_id}] 未保留")

            return _page((_json(record),), offset, max_chars)

        loop = asyncio.get_running_loop()
        if step_id is not None:
            goal = await loop.run_in_executor(AGENT_EXECUTOR, self._store.get_goal_for_step, step_id)

        else:
            goal = await loop.run_in_executor(AGENT_EXECUTOR, self._store.get_goal, goal_id)

        return _page(self._goal_sections(goal, step_id, tasks), offset, max_chars)

    def _goal_sections(self, goal: Goal, step_id: str | None, tasks: dict[str, dict]) -> Iterable[str]:
        links = [link for link in goal.tasks if step_id is None or link.step_id == step_id]
        if step_id is None:
            yield _json(asdict(goal))

        else:
            step = next(step for step in goal.steps if step.id == step_id)
            yield _json({"goal_id": goal.goal_id, **asdict(step), "tasks": [link.task_id for link in links]})

        for link in links:
            record = self._task_record(link.task_id, tasks)
            yield "\n\n" + _json(record or {"task_id": link.task_id, "status": "原记录未保留"})

    def _task_record(self, task_id: str, history: dict[str, dict]) -> dict | None:
        task = self._task_lookup(task_id) if self._task_lookup is not None else None
        data = task.to_dict() if task is not None else history.get(task_id)
        if data is None:
            return None

        return {
            "task_id": task_id,
            "tool_name": data.get("function"),
            "call_id": data.get("call_id"),
            "status": data.get("status"),
            "arguments": data.get("input_params"),
            "result": data.get("results", {}).get("result"),
            "exceptions": data.get("exceptions", []),
        }

    def _windows(self, events: Sequence[AgentHistory]) -> list[_Window]:
        archives = list(reversed(_archived(self._contexts)))
        current = self._contexts.current_window
        openings = {
            event.event_data["session_id"]: (float(event.event_time), event.id)
            for event in events
            if event.event_type is HistoryType.COMP_CONTEXT
            and isinstance(event.event_data, dict) and "session_id" in event.event_data
        }
        windows = []
        previous_end = None
        for position, (closed_at, context) in enumerate(archives):
            start = previous_end
            if start is None:
                # 旧档缺少开窗标记时，以首条已保留的业务消息作为可证明的起点。
                start = openings.get(context.session_id)
                if start is None:
                    first_message = min(
                        (float(p.time) for p in context if not isinstance(p, (SystemPrompt, ToolInput))),
                        default=closed_at,
                    )
                    start = first_message, ""

            following = archives[position + 1][1] if position + 1 < len(archives) else current
            marker = openings.get(following.session_id)
            # 同一时间戳下，换窗事件的 ID 划分新旧窗口。旧记录缺少该事件时，同刻条目留给刚归档的窗口。
            end = closed_at, marker[1] if marker is not None else "\uffff"
            windows.append(_Window(len(archives) - position, context, start, end))
            previous_end = end

        start = previous_end if previous_end is not None else openings.get(current.session_id)
        if start is None:
            start = next((
                (float(event.event_time), event.id) for event in reversed(events)
                if event.event_type is HistoryType.COMP_CONTEXT
            ), None)

        windows.append(_Window(0, current, start, None))
        return windows


def _archived(contexts: AgentContext) -> list[tuple[float, Context]]:
    return sorted(((float(time), context) for time, context in contexts.window_history.items()),
                  key=lambda item: item[0], reverse=True)


def _require_one(*selectors: object) -> None:
    if sum(selector is not None for selector in selectors) != 1:
        raise ValueError("请提供一个定位参数")


def _prompt_entry(prompt: BasePrompt) -> _TimedEntry:
    entry: _TimedEntry = {"id": prompt.id, "time": float(prompt.time), "kind": prompt.contain_type, "role": prompt.role}
    if isinstance(prompt, (ToolCall, ToolResponse)):
        entry["kind"] = "TOOL_CALL" if isinstance(prompt, ToolCall) else "TOOL_RESPONSE"
        entry["tool_name"] = prompt.function_name
        entry["call_id"] = prompt.call_id

    elif isinstance(prompt, ToolInput):
        entry["kind"] = "TOOL_INPUT"
        entry["tool_name"] = prompt.function_name

    return entry


def _anchor(event: AgentHistory) -> _TimedEntry | None:
    if not event.event_id or event.event_type not in (HistoryType.TASK_CREATE, HistoryType.GOAL):
        return None

    entry: _TimedEntry = {"id": event.id, "time": float(event.event_time), "kind": event.event_type.value}
    if event.event_type is HistoryType.TASK_CREATE:
        entry["task_id"] = event.event_id
        data = event.event_data
        if name := data.get("function"):
            entry["tool_name"] = name

        if call_id := data.get("call_id"):
            entry["call_id"] = call_id

        if goal_id := data.get("goal_id"):
            entry["goal_id"] = goal_id

        return entry

    if event.event_type is HistoryType.GOAL:
        data = event.event_data
        action = data["action"]
        if action in ("CREATE", "STEP_START"):
            entry["kind"] = "GOAL_CREATE" if action == "CREATE" else "STEP_START"
            entry["goal_id"] = event.event_id
            if data.get("step_id"):
                entry["step_id"] = data["step_id"]

            return entry

    return None


def _order(entry: _TimedEntry) -> _Position:
    return entry["time"], entry["id"]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _page(parts: Iterable[str], offset: int, max_chars: int) -> RefoldResult:
    remaining = max_chars + 1
    skip = offset
    output = []
    for part in parts:
        if skip >= len(part):
            skip -= len(part)
            continue

        chunk = part[skip:skip + remaining]
        skip = 0
        output.append(chunk)
        remaining -= len(chunk)
        if not remaining:
            break

    return {
        "text": "".join(output)[:max_chars],
        "next_offset": offset + max_chars if not remaining else None,
    }
