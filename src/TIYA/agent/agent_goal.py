from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, TYPE_CHECKING, TypedDict
from uuid import uuid4

from TIYA.executor import AGENT_EXECUTOR

if TYPE_CHECKING:
    from TIYA.agent.agent_store import AgentStore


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
        if self.result is None:
            # 空字符串表示该步骤已经收尾，但没有记录结果摘要。
            self.result = "" if result is None else result

        elif result is not None and result != self.result:
            raise ValueError("步骤已收尾，请用新步骤记录纠正")


@dataclass(frozen=True, slots=True)
class GoalTaskLink:
    task_id: str
    step_id: str | None


@dataclass(frozen=True, slots=True)
class GoalSummary:
    id: str
    target: str
    status: GoalStatus
    working_on: str | None


@dataclass(slots=True)
class Goal:
    id: str
    target: str
    status: GoalStatus = GoalStatus.ACTIVE
    steps: list[GoalStep] = field(default_factory=list)
    tasks: list[GoalTaskLink] = field(default_factory=list)

    @classmethod
    def create(cls, target: str, working_on: str | None = None) -> Goal:
        target = target.strip()
        if not target:
            raise ValueError("target 不能为空")

        steps = [GoalStep.create(working_on)] if working_on is not None else []
        return cls(id=uuid4().hex, target=target, steps=steps)

    @property
    def working_on(self) -> str | None:
        return self.steps[-1].working_on if self.steps else None

    def move_on(self, step: GoalStep, result: str | None = None) -> None:
        self._finish_last_step(result)
        self.steps.append(step)
        self.status = GoalStatus.ACTIVE

    def set_status(self, status: GoalStatus, result: str | None = None) -> None:
        if status in CLOSED_GOAL_STATUSES:
            self._finish_last_step(result)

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
    result: str | None


class _GoalTaskResult(TypedDict):
    task_id: str
    step_id: str | None


class GoalSummaryResult(TypedDict):
    id: str
    target: str
    status: GoalStatus
    working_on: str | None


class GoalResult(GoalSummaryResult):
    steps: list[_GoalStepResult]
    tasks: list[_GoalTaskResult]


def _to_tool_result(goal: Goal) -> GoalResult:
    return {
        "id": goal.id,
        "target": goal.target,
        "status": goal.status,
        "working_on": goal.working_on,
        "steps": [
            {"id": step.id, "working_on": step.working_on, "result": step.result}
            for step in goal.steps
        ],
        "tasks": [
            {"task_id": task.task_id, "step_id": task.step_id}
            for task in goal.tasks
        ],
    }


class AgentGoalManager:
    """Goal SKILL 的工具入口，后台访问 AgentStore，返回可发送给模型的字典。"""

    def __init__(self, store: AgentStore):
        self._store = store

    # 返回值错误，LLM 不关心这个
    async def create_goal(self, target: str, working_on: str | None = None) -> GoalResult:
        """创建持续追踪的目标。
        :param target: 一句话描述要达成的目标。
        :param working_on: 可选，已经开始的第一步。
        """
        goal = Goal.create(target, working_on)
        await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, self._store.insert_goal, goal)
        return _to_tool_result(goal)

    async def list_goals(self) -> list[GoalSummaryResult]:
        """列出目标 ID、目标描述、整体状态和当前步骤摘要。"""
        # noinspection PyTypeChecker
        summaries = await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, self._store.list_goals)
        return [
            {"id": goal.id, "target": goal.target, "status": goal.status, "working_on": goal.working_on}
            for goal in summaries
        ]

    async def get_goal(self, goal_id: str) -> GoalResult:
        """查看目标的步骤与关联的执行任务。
        :param goal_id: 同一个 Agent 内的目标 ID。
        """
        goal = await asyncio.get_running_loop().run_in_executor(
            AGENT_EXECUTOR, self._store.get_goal, goal_id
        )
        return _to_tool_result(goal)

    async def move_on(
            self,
            goal_id: str,
            working_on: str,
            result: str | None = None,
    ) -> GoalResult:
        """收尾上一步并开启新一步。已结束目标会重新进入 ACTIVE。
        :param goal_id: 要推进的目标 ID。
        :param working_on: 新步骤的内容。
        :param result: 上一步的结果摘要。开启第一步或续接已收尾步骤时可省略。
        """
        step = GoalStep.create(working_on)
        return await self._update_goal(goal_id, lambda goal: goal.move_on(step, result))

    async def set_goal_status(
            self,
            goal_id: str,
            status: GoalStatusInput,
            result: str | None = None,
    ) -> GoalResult:
        """修改整个目标的状态。可把已完成或失败的目标重开为 ACTIVE。
        :param goal_id: 要修改的目标 ID。
        :param status: 整个目标的新状态。
        :param result: 在 DONE、FAIL 或 CANCELED 时填写最后一步的结果摘要。
        """
        next_status = GoalStatus(status)
        return await self._update_goal(goal_id, lambda goal: goal.set_status(next_status, result))

    async def _update_goal(self, goal_id: str, update: Callable[[Goal], None]) -> GoalResult:
        goal = await asyncio.get_running_loop().run_in_executor(
            AGENT_EXECUTOR, self._store.update_goal, goal_id, update
        )
        return _to_tool_result(goal)
