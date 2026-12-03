from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Literal, TYPE_CHECKING, TypedDict
from uuid import uuid4

from TIYA.executor import AGENT_EXECUTOR

if TYPE_CHECKING:
    from TIYA.agent.agent_store import AgentStore
    from TIYA.agent.agent_structure import AgentHistoryManager


class GoalStatus(StrEnum):
    ACTIVE = "ACTIVE"
    WAITING = "WAITING"
    DONE = "DONE"
    FAIL = "FAIL"
    CANCELED = "CANCELED"


CLOSED_GOAL_STATUSES = frozenset({GoalStatus.DONE, GoalStatus.FAIL, GoalStatus.CANCELED})
GoalStatusInput = Literal["ACTIVE", "WAITING", "DONE", "FAIL", "CANCELED"]


@dataclass(slots=True)
class GoalStep:
    id: str
    working_on: str
    result: str | None = None

    @classmethod
    def create(cls, working_on: str) -> GoalStep:
        text = working_on.strip()
        if not text:
            raise ValueError("working_on 不能为空")

        return cls(id=uuid4().hex, working_on=text)

    def finish(self, result: str | None) -> None:
        if result is not None:
            self.result = result

        elif self.result is None:
            # 空字符串表示该步骤已经收尾，但没有记录结果摘要。
            self.result = ""


@dataclass(frozen=True, slots=True)
class GoalTaskLink:
    task_id: str
    step_id: str | None


@dataclass(frozen=True, slots=True)
class GoalSummary:
    goal_id: str
    target: str
    status: GoalStatus
    working_on: str | None
    result: str | None = None


@dataclass(slots=True)
class Goal:
    goal_id: str
    target: str
    status: GoalStatus = GoalStatus.ACTIVE
    steps: list[GoalStep] = field(default_factory=list)
    tasks: list[GoalTaskLink] = field(default_factory=list)
    result: str | None = None

    @classmethod
    def create(cls, target: str, working_on: str | None = None) -> Goal:
        target = target.strip()
        if not target:
            raise ValueError("target 不能为空")

        steps = [GoalStep.create(working_on)] if working_on is not None else []
        return cls(goal_id=uuid4().hex, target=target, steps=steps)

    @property
    def working_on(self) -> str | None:
        return self.steps[-1].working_on if self.steps else None

    def move_on(self, step: GoalStep, result: str | None = None) -> None:
        self._finish_last_step(result)
        self.steps.append(step)
        self.status = GoalStatus.ACTIVE

    def set_status(self, status: GoalStatus, result: str | None = None) -> None:
        if status in CLOSED_GOAL_STATUSES:
            self._finish_last_step(None)
            if result is not None:
                self.result = result

        elif result is not None:
            raise ValueError("只有结束目标时可以填写最后一步的结果")

        self.status = status

    def _finish_last_step(self, result: str | None) -> None:
        if self.steps:
            self.steps[-1].finish(result)

        elif result is not None:
            raise ValueError("没有可填写结果的上一步")


class GoalNotFoundError(ValueError):
    """当前 Agent 内找不到所指定的 Goal。"""


class _GoalStepResult(TypedDict):
    id: str
    working_on: str
    tasks: list[str]
    result: str | None


class GoalSummaryResult(TypedDict):
    goal_id: str
    target: str
    status: GoalStatus
    working_on: str | None
    result: str | None


class _GoalOverviewResult(TypedDict):
    goals: list[GoalSummaryResult]
    message: str


class _GoalMoveOnResult(TypedDict):
    prev_step: _GoalStepResult | None
    new_step: _GoalStepResult


class _GoalInfoResult(TypedDict):
    goal_id: str
    target: str
    status: GoalStatus
    working_on: str | None
    result: str | None
    steps: list[_GoalStepResult]


def _task_ids_by_step(goal: Goal) -> dict[str, list[str]]:
    task_ids: dict[str, list[str]] = {}
    for task in goal.tasks:
        if task.step_id is not None:
            task_ids.setdefault(task.step_id, []).append(task.task_id)

    return task_ids


def _to_step_result(step: GoalStep, task_ids: dict[str, list[str]]) -> _GoalStepResult:
    return {
        "id": step.id,
        "working_on": step.working_on,
        "tasks": task_ids.get(step.id, []),
        "result": step.result,
    }


def _to_goal_summary(goal: GoalSummary) -> GoalSummaryResult:
    return {
        "goal_id": goal.goal_id,
        "target": goal.target,
        "status": goal.status,
        "working_on": goal.working_on,
        "result": goal.result,
    }


def _to_goal_info(goal: Goal) -> _GoalInfoResult:
    task_ids = _task_ids_by_step(goal)
    return {
        "goal_id": goal.goal_id,
        "target": goal.target,
        "status": goal.status,
        "working_on": goal.working_on,
        "result": goal.result,
        "steps": [_to_step_result(step, task_ids) for step in goal.steps],
    }


class AgentGoalManager:
    """Goal SKILL 的工具入口，后台访问 AgentStore，返回可发送给模型的字典。"""

    def __init__(
            self,
            store: AgentStore,
            history: AgentHistoryManager | None = None,
            *,
            offload: Callable[..., Awaitable] | None = None,
    ):
        self._store = store
        self._history = history
        self._offload = offload
        # 同一 Agent 的 Goal 写入和打标按同一个顺序完成。
        self._write_lock = asyncio.Lock()

    async def create_goal(self, target: str, working_on: str | None = None) -> str:
        """
        创建一个目标，返回可持久跟踪的 goal_id。
        :param target: 一句话描述要做什么/达成什么目标。
        :param working_on: 可选，当前的第一个步骤，不传入则为空步骤。
        :return: goal_id。
        """
        goal = Goal.create(target, working_on)
        async with self._write_lock:
            await self._run_io(self._store.insert_goal, goal)
            if self._history is not None:
                step_id = goal.steps[0].id if goal.steps else None
                self._history.goal_event("CREATE", goal.goal_id, step_id)

        return goal.goal_id

    async def list_goals(
            self,
            tail: int = 10,
    ) -> _GoalOverviewResult:
        """
        列出当前所有目标。
        :param tail: 列出最新的多少个目标，默认10个。
        :return: 返回 goals 和 message。每条目标摘要含 goal_id、target、status、working_on 和 result。
        """
        # tail=0 时读一条以区分空库和主动请求空列表。
        stored_tail = 1 if tail == 0 else tail
        summaries = await self._run_io(self._store.list_goals, stored_tail)
        goals = [_to_goal_summary(goal) for goal in summaries] if tail else []
        return {
            "goals": goals,
            "message": f"返回 {len(goals)} 个目标" if summaries else "当前还没有目标",
        }

    async def list_active_goals(self) -> list[GoalSummaryResult]:
        """供 Agent 读取全部 ACTIVE 和 WAITING 目标的摘要，按创建顺序返回。"""
        query = partial(self._store.list_goals, active_only=True)
        summaries = await self._run_io(query)
        return [_to_goal_summary(goal) for goal in summaries]

    async def latest_moved_goal(self) -> GoalSummary | None:
        """Read the most recently advanced goal, including a previously closed one."""
        return await self._run_io(self._store.latest_moved_goal)

    async def get_goal(self, goal_id: str) -> _GoalInfoResult:
        """
        获取指定目标的详细信息。
        :param goal_id: 目标id。
        :return: 成功: 操作结果字典; 失败: 抛出异常。
        """
        goal = await asyncio.get_running_loop().run_in_executor(
            AGENT_EXECUTOR, self._store.get_goal, goal_id
        )
        return _to_goal_info(goal)

    async def move_on(
            self,
            goal_id: str,
            working_on: str,
            result: str | None = None,
    ) -> _GoalMoveOnResult:
        """
        推进指定目标进下一个步骤。
        :param goal_id: 目标id。
        :param working_on: 一句话描述下一个步骤要做的事情。
        :param result: 可选。传入时写入或更新上一步的结果，包括已收尾的步骤。省略时保留已有结果，首次开启步骤时省略。
        :return: 操作结果字典
        """
        step = GoalStep.create(working_on)
        async with self._write_lock:
            goal = await self._update_goal(
                goal_id, lambda goal: goal.move_on(step, result), mark_move_on=True,
            )
            if self._history is not None:
                self._history.goal_event("STEP_START", goal_id, step.id)

        task_ids = _task_ids_by_step(goal)
        return {
            "prev_step": _to_step_result(goal.steps[-2], task_ids) if len(goal.steps) > 1 else None,
            "new_step": _to_step_result(goal.steps[-1], task_ids),
        }

    async def set_goal_status(
            self,
            goal_id: str,
            status: GoalStatusInput,
            result: str | None = None,
    ) -> _GoalInfoResult:
        """
        设置目标状态。已完成的目标也可设置，并重新启用。
        :param goal_id: 目标id。
        :param status: 新的目标状态，当设置为 `DONE/FAIL/CANCELED` 目标会退出活跃状态。
        :param result: 可选，一句话描述目标的整体结果，可只在目标完成/失败/取消时填写。
        :return: 操作结果字典
        """
        next_status = GoalStatus(status)
        closed = False

        def update(goal: Goal) -> None:
            nonlocal closed
            previous_status = goal.status
            goal.set_status(next_status, result)
            closed = previous_status not in CLOSED_GOAL_STATUSES and next_status in CLOSED_GOAL_STATUSES

        async with self._write_lock:
            goal = await self._update_goal(goal_id, update)
            if closed and self._history is not None:
                self._history.goal_event("CLOSE", goal_id)

        return _to_goal_info(goal)

    async def _update_goal(
            self,
            goal_id: str,
            update: Callable[[Goal], None],
            *,
            mark_move_on: bool = False,
    ) -> Goal:
        write = partial(self._store.update_goal, goal_id, update, mark_move_on=mark_move_on)
        return await self._run_io(write)

    async def _run_io(self, function: Callable, *args):
        if self._offload is not None:
            return await self._offload(function, *args)

        return await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, function, *args)
