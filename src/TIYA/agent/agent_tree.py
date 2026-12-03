from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from TIYA.LLM_connect import Prompts, SystemPrompt, TextPrompt
from TIYA.agent.agent_structure import TaskStatus
from TIYA.agent_tools.goal.tools.agent_goal import GoalStatus, GoalSummaryResult
from TIYA.logger import get_logger

if TYPE_CHECKING:
    from TIYA.agent.agent import BaseAgent


class AgentNeighbour(TypedDict):
    agent_id: str
    name: str
    level: str
    target: str


class AgentNeighbours(TypedDict):
    parent: AgentNeighbour | None
    children: list[AgentNeighbour]


class AgentStatus(AgentNeighbour):
    working_on: str
    goals: list[GoalSummaryResult]
    running_tasks: list[dict]


class AgentTree:
    """Own a BaseAgent's direct children and resolve operations on neighbours."""

    def __init__(self, owner: BaseAgent, parent: BaseAgent | None):
        self._owner = owner
        self.parent = parent
        self._children: dict[str, BaseAgent] = {}
        self._lock = asyncio.Lock()

    async def create_sub_agent(
            self,
            agent_target: str,
            *,
            agent_level: str = "sub_agent",
            goals: list[str] | None = None,
            first_prompt: str | TextPrompt | Prompts | None = None,
    ) -> BaseAgent:
        from TIYA.agent.agent import BaseAgent

        agent_target = agent_target.strip()
        initial_goals = [goal.strip() for goal in goals or ()]
        if not agent_target or any(not goal for goal in initial_goals):
            raise ValueError("Agent 和初始 Goal 的目标不能为空")

        if isinstance(first_prompt, str):
            first_prompt = TextPrompt("user", first_prompt)

        async with self._lock:
            if not self._owner._initiated:
                raise RuntimeError("当前 Agent 尚未就绪或正在关闭")

            child = BaseAgent(
                host_id=self._owner.display_uid,
                data_path=self._owner._root_data_path,
                agent_name=self._owner.name,
                agent_level=agent_level,
                control_timeout=self._owner.control_timeout,
                terminal_mode=self._owner._terminal_mode,
                logger=get_logger(),
                agent_target=agent_target,
                _parent=self._owner,
            )
            try:
                config = self._owner.control.config
                config.logger = child._logger
                child.control.setting(config)
                child.control_retry_limit = self._owner.control_retry_limit
                child.pin_policy = self._owner.pin_policy
                system = self._owner.control.context.system
                prepare = asyncio.create_task(self._prepare_child(child, initial_goals, system))
                await self._owner._wait_for_persistence(prepare)
                if not self._owner._initiated:
                    raise RuntimeError("父 Agent 已关闭")

                self._children[child.id] = child
                if first_prompt is not None:
                    child._post_run(first_prompt, from_user=True, merge=False)

            except BaseException:
                await self._dispose_child(child)
                raise

            return child

    async def _prepare_child(
            self,
            child: BaseAgent,
            goals: list[str],
            system: SystemPrompt | None,
    ) -> None:
        await child._initiate_agent(send_initial=False)
        if not child._initiated:
            raise RuntimeError("子 Agent 初始化失败")

        if system is not None:
            child.control.add_context(SystemPrompt(system.text))

        for target in goals:
            await child._goals.create_goal(target)

    @staticmethod
    def _summary(agent: BaseAgent) -> AgentNeighbour:
        return {
            "agent_id": agent.id,
            "name": agent.name,
            "level": agent.level,
            "target": agent.target,
        }

    def _get_neighbour(self, agent_id: str) -> BaseAgent:
        if self.parent is not None and self.parent.id == agent_id:
            return self.parent

        if agent_id in self._children:
            return self._children[agent_id]

        raise KeyError(f"Agent [{agent_id}] 不是直属邻居")

    async def list_agent_neighbours(self) -> AgentNeighbours:
        """列出当前 Agent 的直属父节点与子节点。"""
        return {
            "parent": self._summary(self.parent) if self.parent is not None else None,
            "children": [self._summary(child) for child in self._children.values()],
        }

    async def send_agent_message(self, agent_id: str, message: str) -> bool:
        """向直属邻居投递文本消息。返回是否受理，回复由接收方另行发送。"""
        if not message.strip():
            raise ValueError("消息不能为空")

        target = self._get_neighbour(agent_id)
        prompt = TextPrompt("user", f"来自 Agent {self._owner.name} [{self._owner.id}] 的消息\n\n{message}")
        return target._post_run(prompt, from_user=target is not self.parent, merge=True)

    async def get_agent_status(self, agent_id: str) -> AgentStatus:
        """读取直属邻居的目标、Goal 摘要和正在执行的任务。"""
        agent = self._get_neighbour(agent_id)
        async with agent.multi_agent._lock:
            if not agent._initiated:
                raise LookupError(f"Agent [{agent_id}] 已关闭")

            goals = (await agent._goals.list_goals())["goals"]
            focus = await agent._goals.latest_moved_goal()
            active_goals = await agent._goals.list_active_goals()
            tasks = agent._get_task_lookup(schedule=True)
            running = [
                {"task_id": task.id, "task_name": task.name, "tool_name": next(iter(task.function))}
                for task in tasks.values()
                if task.status is TaskStatus.RUNNING
            ]

        if focus is not None and (active_goals or running):
            verb = "正在推进" if focus.status is GoalStatus.ACTIVE else "最近推进"
            working_on = f"{verb} {focus.target}"

        elif running:
            working_on = "正在处理任务"

        elif active_goals:
            working_on = "等待开始推进目标"

        elif goals and all(goal["status"] is GoalStatus.DONE for goal in goals):
            working_on = "已完成所有任务，等待指示中"

        else:
            working_on = "等待指示中"

        return {**self._summary(agent), "working_on": working_on, "goals": goals, "running_tasks": running}

    async def close_sub_agent(self, agent_id: str) -> bool:
        """关闭直属子 Agent 及其后代，清理它们的独立运行数据。"""
        async with self._lock:
            if agent_id not in self._children:
                raise KeyError(f"Agent [{agent_id}] 不是直属子节点")

            await self._close_child(agent_id)

        return True

    async def close_children(self) -> None:
        errors = []
        async with self._lock:
            for agent_id in list(self._children):
                try:
                    await self._close_child(agent_id)
                except Exception as exc:
                    errors.append(exc)

        if errors:
            raise ExceptionGroup("子 Agent 关闭失败", errors)

    async def _close_child(self, agent_id: str) -> None:
        disposal = asyncio.create_task(self._dispose_child(self._children[agent_id]))
        await self._owner._wait_for_persistence(disposal)

    async def _dispose_child(self, child: BaseAgent) -> None:
        await child._shutdown(persist=False)
        root = self._owner._root_data_path.resolve()
        expected = root / "sub_agent" / child.id
        if child._data_path.resolve() != expected:
            raise ValueError(f"子 Agent 数据目录越界: {child._data_path}")

        await asyncio.to_thread(_remove_child_data, expected)
        self._children.pop(child.id, None)


def _remove_child_data(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)

