"""
agent.py
存放了基本的Agent主体框架
"""

from __future__ import annotations
__version__ = "0.4.2"

import copy
import time
import json
import traceback
import inspect
import asyncio
import contextvars
import weakref
from typing import Callable, Awaitable, Any, TYPE_CHECKING, Literal, TypedDict, get_type_hints
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from hashlib import blake2b
from functools import partial
from datetime import datetime
from uuid import uuid4
from TIYA.logger import get_logger, BlockHandle
from TIYA.config import SETTING_CFG, PROMPTS_DIR, BASE_SKILL_DIR
from TIYA.executor import AGENT_EXECUTOR
from TIYA.params_validator import validate_tool_arguments
from TIYA.utils import debug, timestamp2text
from TIYA.agent.agent_prompt import AgentPrompt
from TIYA.agent.agent_structure import (AgentTask, AgentScheTask, AgentTaskQueue, AgentHistoryManager, AgentContext,
                                        AgentHistory, Trigger, AgentScheTaskManage, _ts_done, SubTaskError,
                                        translate_task_status, CallbackMode, TaskStatus)
from TIYA.agent.agent_runtime import AgentWorkerManager, should_retry_task, task_goal_id
from TIYA.agent.agent_context_compression import CompressContextData, compress as compress_agent_context
from TIYA.agent.agent_context_pin import PinContent, PinPolicy, collect_pin_content
from TIYA.agent.agent_store import AgentSnapshot, AgentStore
from TIYA.agent.agent_run_queue import AgentRunQueue
from TIYA.agent.agent_tree import AgentTree
from TIYA.agent.agent_skill import ObjectToolsMethods, SkillManager
from TIYA.agent.agent_object_tool import (
    _ObjectExecuteResult, ObjectReturnContract, ObjectToolError, ObjectToolAttributeError,
    ObjectToolProxyNotFoundError, ObjectToolRegistrationError, ObjectToolReturnTypeError, object_class_key,
)
# from TIYA.agent.web_search import WebSearch
from TIYA.agent_tools.acm.tools.agent_acm import AgentACM, build_acm_prompt
from TIYA.agent_tools.basic_ops.tools.runtime import BasicOps, TerminalMode
from TIYA.agent_tools.basic_ops.tools.shell import ShellSession
from TIYA.agent_tools.goal.tools.agent_goal import AgentGoalManager
from TIYA.agent_tools.refold.tools.agent_refold import AgentRefold
from .agent_scheduler import AsyncSchedulerManager, _AGENTS
from TIYA.time_id import next_time_id
from TIYA.LLM_connect import (Chat, Prompts, Context, ContextOverflowError, ContextEmptyError,
                              ToolCall, TextPrompt, build_tool_payloads, ToolInput, SystemPrompt,
                              ToolResponse, parse_llm_setting)


if TYPE_CHECKING:
    from TIYA.logger import Logger, LogHandle


_log = get_logger()

_TOOL_NOT_FOUND = "#缺失函数"
_PARAMS_ERROR = "#参数错误"

class ToolNotExistError(KeyError):
    """工具不存在"""
    ...


class ToolArgumentsError(ValueError):
    """传入参数错误"""
    ...


class _ToolConfig(TypedDict):
    wait: bool
    callback: Literal["ALWAYS", "EXCEPTION", "NEVER", "CALL"]


class _ToolEvent(TypedDict):
    skill_name: str
    tool_name: str
    coalesce_key: str
    content: list[Any]


class BaseAgent:
    """Agent基类，不实现任何业务逻辑"""
    _TOOL_EVENT_LIMIT = 512
    _TOOL_EVENT_BYTES = 16 * 1024
    _TOOL_EVENT_BATCH_BYTES = 24 * 1024
    _TOOL_EVENT_RETRY_DELAY = 1.0

    def __init__(
            self,
            host_id: str,  # 群号或者QQ号
            data_path: Path,
            *,
            llm_preset: str = "",
            agent_name: str = "",
            agent_level: str = "UNDEFINED",
            system_prompt: SystemPrompt | AgentPrompt | str | Path = None,
            initiate_prompt: AgentPrompt | Path = None,
            control_timeout: float = -1,
            logger: BlockHandle | Logger = None,
            terminal_mode: TerminalMode = "disable",
            agent_target: str = "",
            _parent: BaseAgent | None = None,
    ):
        if logger is None:
            logger = _log

        if control_timeout <= 0:
            control_timeout = SETTING_CFG.Agent.AgentControlTimeout  # 默认15分钟

        # 元数据
        self.id = str(next_time_id())
        self.display_uid = host_id
        self.name = agent_name
        self.level = agent_level
        self._target = agent_target
        self._root_data_path = data_path.resolve()
        self._data_path = data_path
        if _parent is not None:
            child_root = self._root_data_path / "sub_agent"
            if child_root.resolve() != child_root:
                raise ValueError(f"子 Agent 数据目录越界: {child_root}")

            self._data_path = child_root / self.id
            self._data_path.mkdir(parents=True)

        else:
            self._data_path.mkdir(parents=True, exist_ok=True)

        self.control_timeout = control_timeout

        # 内置prompt
        self._baseline: None | AgentPrompt = None
        self._initiate_prompts: list[AgentPrompt] = []
        self._system_prompt = system_prompt
        self._init_prompt = initiate_prompt
        self._terminal_mode = terminal_mode

        # 数据结构
        self.multi_agent = AgentTree(self, _parent)
        self._history = AgentHistoryManager()
        self._store = AgentStore(self._data_path)
        self._task_queue = AgentTaskQueue()
        self._schedule_tasks = AgentScheTaskManage()
        self._context = AgentContext()
        self._acm: AgentACM | None = None
        self._scheduler = AsyncSchedulerManager(self.id, self._schedule_tasks, self._store)
        self._skills = SkillManager(
            self._root_data_path,
            self.level,
            self.register_function,
            self.uninstall_tools_source,
        )
        # self._websearch = WebSearch()
        # noinspection PyTypeChecker
        self._basic_ops = BasicOps(
            self._skills.temp_dir, self._terminal_mode, self.enqueue_tool_event,
        )

        # 容器
        self._prompts: dict[str, dict[str, AgentPrompt]] = {}
        self._functions: dict[str, Callable[..., Awaitable | Any]] = {}
        self._functions_name_mapping: dict[str, str] = {}  # 函数名与任务名的映射表
        self._functions_source_mapping: dict[str, dict[str, str]] = {}  # 外部函数名与调用函数名的映射
        self._last_call_ids: dict[str, str] = {}  # {call_id: task_id}
        self._merge_calls = []
        self.tools: dict[str, Callable[..., Awaitable | Any]] = {}  # 要注入LLM的TOOL INPUT

        # 配置
        self.pin_policy: PinPolicy | None = None
        self.functions_default_setting: dict[str, _ToolConfig] = {
            "create_task": {"wait": True, "callback": "EXCEPTION"},
            "create_schedule_task": {"wait": True, "callback": "EXCEPTION"},
            "cancel_schedule_task": {"wait": True, "callback": "NEVER"},
            "list_tasks": {"wait": True, "callback": "CALL"},
            "get_task_info": {"wait": True, "callback": "CALL"},
            "list_external_tools": {"wait": True, "callback": "CALL"},
            "memorandum": {"wait": False, "callback": "ALWAYS"},
            "run_external_tool": {"wait": True, "callback": "EXCEPTION"},
            "object_method_executor": {"wait": True, "callback": "EXCEPTION"},
            "load_external_tool": {"wait": True, "callback": "CALL"},
        }

        # 请求和任务循环
        self.control = Chat(logger=logger)  # 主控LLM
        self._run_queue: AgentRunQueue | None = None
        self.task_runner = AgentWorkerManager(self._task_queue, self.callback)
        self._task_offload: Callable[..., Awaitable] | None = None
        if _parent is not None:
            self._task_offload = self.task_runner.run_blocking

        self._goals = AgentGoalManager(self._store, self._history, offload=self._task_offload)

        # 状态位和工具
        self.control_retry_limit: int = SETTING_CFG.Agent.AgentControlRetryLimit  # 默认3
        self._initiated = False
        self._initial_prompt_pending = _parent is not None
        self._closed = False
        self._suspending = False
        self._react_times = 0
        self._retry_times = 0  # 如果失败过多自动回滚，防止卡死
        self.event = asyncio.Event()
        self.event.set()
        self.suspend_event = asyncio.Event()
        self.suspend_event.set()
        self._persistence_lock = asyncio.Lock()
        self._cb_merge_lock = asyncio.Lock()
        self._tool_events: dict[str, tuple[_ToolEvent, int]] = {}
        self._tool_event_task: asyncio.Task | None = None
        self._logger = logger
        self._status_handle: LogHandle | None = None
        _AGENTS[self.id] = weakref.proxy(self)

        if llm_preset:
            self.modify_agent(llm_preset=llm_preset)

    # =========================================================
    # HOOK 区，存放各种 HOOK
    # =========================================================

    async def before_initiate(self):
        """预留初始化钩子"""
        ...

    async def after_run(self, run_result: Prompts | None):
        """预留运行一轮后的钩子"""
        self._schedule_tool_event_delivery()

    # =========================================================
    # 系统初始化区
    # =========================================================

    async def edit_system_prompt(self, prompt: SystemPrompt | AgentPrompt | str = None):
        if not self._baseline:
            self._logger.warning(f"{self._log_prefix()} 未载入基线提示词")
            system_prompt = ""

        else:
            system_prompt = await self._baseline.get_prompt()

        if prompt is None:
            pass

        elif isinstance(prompt, SystemPrompt):
            system_prompt += prompt.text

        elif isinstance(prompt, AgentPrompt):
            system_prompt += await prompt.get_prompt()

        elif isinstance(prompt, str):
            system_prompt += prompt

        else:
            raise TypeError

        if not system_prompt and self.control.context.system is None:
            raise ValueError(f"{self._log_prefix()} 未载入系统提示词")

        new_system = SystemPrompt(system_prompt)
        self.control.add_context(new_system)

    async def add_system_prompt(self, prompt: SystemPrompt | str | AgentPrompt):
        if not self.control.context.system:
            await self.edit_system_prompt()

        system_prompt = self.control.context.system
        if isinstance(prompt, SystemPrompt):
            if not prompt:
                return

            system_prompt.text += prompt.text

        elif isinstance(prompt, str):
            if not prompt:
                return

            system_prompt.text += prompt

        elif isinstance(prompt, AgentPrompt):
            prompt = await prompt.get_prompt()
            if not prompt:
                return

            system_prompt.text += prompt

        else:
            raise TypeError

        new_system = SystemPrompt(system_prompt.text)
        self.control.add_context(new_system)

    async def reload_system_prompt(self):
        system_prompt = self.get_last_version_prompt("system_prompt")
        old_system = self.control.context.system.text
        if system_prompt is None:
            system_prompt = await self._parse_system_prompt()

        if system_prompt is None:
            self._logger.error(f"{self._log_prefix()} 找不到可用的系统提示词")
            return

        await self.edit_system_prompt(system_prompt)
        new_system = self.control.context.system.text
        self._history.reload_context(data={
            "old_system": old_system,
            "new_system": new_system
        })

    def add_initiate_prompts(self, prompt: AgentPrompt | list[AgentPrompt]):
        if isinstance(prompt, list):
            self._initiate_prompts.extend(prompt)

        else:
            self._initiate_prompts.append(prompt)

    def _load_baseline_prompt(self):
        baseline_dir = PROMPTS_DIR / "baseline"
        if not baseline_dir.is_dir():
            raise FileNotFoundError("基线prompt文件丢失")

        baseline = self.register_prompt(
            "基线系统提示词",
            baseline_dir,
            description="基线系统提示词，无业务逻辑，需要配合具体业务系统提示词使用",
            role="system"
        )
        self._baseline = baseline

    def _load_basic_initiate_prompt(self):
        builtin_initiate_dir = PROMPTS_DIR / "base_initiate"
        if not builtin_initiate_dir.is_dir():
            raise FileNotFoundError("内置初始化prompt文件丢失")

        initiate_prompt = self.register_prompt(
            "内置初始化提示词",
            builtin_initiate_dir,
            description="内置初始化提示词，可按需修改",
            role="user"
        )
        self.add_initiate_prompts(initiate_prompt)

    async def _inject_initiate_prompt(self) -> Prompts:
        injection = Prompts()
        final_prompt = ""
        initiate_prompt = ""
        for prompt in self._initiate_prompts:
            initiate_prompt += await prompt.get_prompt()

        skill_prompt = "\n\n已安装 SKILL : \n\n"
        skill_list = self._skills.list_skills()
        for i, skill in enumerate(skill_list, start=1):
            for k, v in skill.items():
                skill_prompt += f"{i}. {k}: {v}\n"

        if initiate_prompt:
            final_prompt += initiate_prompt

        if skill_list:
            final_prompt += skill_prompt

        if self._acm is not None:
            acm_prompt = build_acm_prompt(self._acm.snapshot())
            if final_prompt:
                acm_prompt.text = f"{final_prompt}\n\n{acm_prompt.text}"

            injection.append(acm_prompt)

        elif final_prompt:
            injection.append(TextPrompt("user", final_prompt))

        return injection

    async def _send_initiate_post(self):
        if not self.control.context.system:
            await self.edit_system_prompt()

        if not self.control.context.has_content:
            injection = await self._inject_initiate_prompt()
            try:
                await asyncio.wait_for(self.run(injection, from_user=False), timeout=SETTING_CFG.Agent.AgentWorkerTimeout)

            except asyncio.TimeoutError:
                self._logger.error(f"{self._log_prefix()} 自动初始化失败")

    async def _parse_system_prompt(self) -> AgentPrompt | str | None:
        if self._system_prompt is None:
            return None

        elif isinstance(self._system_prompt, Path):
            system_prompt = self.register_prompt(
                name="system_prompt",
                path=self._system_prompt,
                description="系统提示词",
                role="system"
            )

        elif isinstance(self._system_prompt, AgentPrompt):
            system_prompt = await self._system_prompt.get_prompt()

        elif isinstance(self._system_prompt, SystemPrompt):
            system_prompt = self._system_prompt.text

        elif isinstance(self._system_prompt, str):
            system_prompt = self._system_prompt

        else:
            raise TypeError(f"{self._log_prefix()}输入系统提示词类型错误")

        return system_prompt

    async def _parse_initiate_prompt(self) -> AgentPrompt | None:
        if self._init_prompt is None:
            return None

        elif isinstance(self._init_prompt, Path):
            init_prompt = self.register_prompt(
                name="initiate_prompt",
                path=self._init_prompt,
                description="初始化提示词",
                role="user"
            )

        elif isinstance(self._init_prompt, AgentPrompt):
            self._prompts.setdefault(self._init_prompt.name, {})[self._init_prompt.version] = self._init_prompt
            init_prompt = self._init_prompt

        else:
            raise TypeError(f"{self._log_prefix()}输入初始化提示词类型错误")

        return init_prompt

    async def _initiate_agent(
            self,
            system_prompt: AgentPrompt = None,
            initiate_prompt : AgentPrompt = None,
            *,
            send_initial: bool = True,
    ):
        if system_prompt is None:
            system_prompt = await self._parse_system_prompt()

        if initiate_prompt is None:
            initiate_prompt = await self._parse_initiate_prompt()

        await self.before_initiate()
        self._load_internal_tools()
        self._load_baseline_prompt()
        if not initiate_prompt:
            if not self._initiate_prompts:
                self._load_basic_initiate_prompt()

        else:
            self.add_initiate_prompts(initiate_prompt)

        self._load_prompt()
        self._skills.initiate()
        self._load_basic_ops()
        self._load_goal_skill()
        self._load_multi_agent_skill()
        await self._load_acm_skill()
        self._load_refold_skill()
        # self._load_websearch()
        await self._load_state()
        self.control.replace_context(self._context.current_window)
        self._tools_input()
        await self.edit_system_prompt(system_prompt)
        await self._scheduler.start(self._functions)
        self._update_scheduled_tasks()
        if not self._last_call_ids:
            self._clear_lost_tool_call()

        if self._check_initiate():
            self._initiated = True

        if send_initial:
            await self._send_initiate_post()

    def _load_internal_tools(self):
        (
        #     self.register_function(
        #     self.create_task,
        #     display_name="创建普通任务"
        # ),
         self.register_function(
            self.create_schedule_task,
            display_name="创建定时任务"
        ), self.register_function(
            self.cancel_schedule_task,
            display_name="取消定时任务"
        ), self.register_function(
            self.list_tasks,
            display_name="获取任务列表"
        ), self.register_function(
            self.get_task_info,
            display_name="获取任务详情"
        ), self.register_function(
            self.list_external_tools,
            display_name="获取外部工具"
        ), self.register_function(
            self.load_external_tool,
            display_name="加载外部工具"
        ), self.register_function(
            self.run_external_tool,
            display_name="调用外部工具"
        ), self.register_function(
            self.memorandum,
            display_name="备忘录"
        ),)
        self.register_function(self.object_method_executor, display_name="执行对象方法")
        self.register_function(
            self._empty_tool,
            nickname=_TOOL_NOT_FOUND
        ),
        self.register_function(
            self._params_error,
            nickname=_PARAMS_ERROR
        )

        # self.tools[self.create_task.__name__] = self.create_task
        self.tools[self.create_schedule_task.__name__] = self.create_schedule_task
        self.tools[self.cancel_schedule_task.__name__] = self.cancel_schedule_task
        self.tools[self.list_tasks.__name__] = self.list_tasks
        self.tools[self.get_task_info.__name__] = self.get_task_info
        self.tools[self.list_external_tools.__name__] = self.list_external_tools
        self.tools[self.load_external_tool.__name__] = self.load_external_tool
        self.tools[self.run_external_tool.__name__] = self.run_external_tool
        self.tools[self.memorandum.__name__] = self.memorandum
        self.tools[self.object_method_executor.__name__] = self.object_method_executor

    def _tools_input(self):
        existing = {tool.function_name for tool in self.control.tools}
        tools = [ToolInput(tool) for name, tool in self.tools.items() if name not in existing]
        self.control.add_tools(tools)

    def _check_initiate(self) -> bool:
        for tool in self.control.context.tools:  # type: ToolInput
            if tool.function_name not in self._functions:
                self._logger.error(f"{self._log_prefix()}有内置工具缺失，初始化失败")
                return False

        return True

    @property
    def running(self) -> bool:
        return not self.event.is_set()

    @property
    def suspending(self) -> bool:
        return self._suspending

    async def start(
            self,
            system_prompt: AgentPrompt = None,
            initiate_prompt: AgentPrompt = None
    ):
        await self._initiate_agent(system_prompt, initiate_prompt)

    @property
    def target(self) -> str:
        return self._target

    async def create_sub_agent(
            self,
            agent_target: str,
            *,
            agent_level: str = "sub_agent",
            goals: list[str] | None = None,
            first_prompt: str | TextPrompt | Prompts | None = None,
    ) -> BaseAgent:
        """Start a direct child and optionally put its first request in the queue."""
        return await self.multi_agent.create_sub_agent(
            agent_target, agent_level=agent_level, goals=goals, first_prompt=first_prompt,
        )

    async def shutdown(self):
        if self.multi_agent.parent is not None:
            raise PermissionError("子 Agent 必须由其直属父节点关闭")

        await self._shutdown()

    async def _shutdown(self, *, persist: bool = True) -> None:
        if self._closed:
            return

        self._initiated = False
        self.suspend_event.set()
        if self._tool_event_task is not None:
            self._tool_event_task.cancel()
            await asyncio.gather(self._tool_event_task, return_exceptions=True)

        self._tool_events.clear()
        if self._run_queue is not None:
            await self._run_queue.close()

        try:
            await self.multi_agent.close_children()

        finally:
            if persist:
                # 保存仍在执行的任务，重启后由队列按既有规则恢复。
                await self.save_agent_async(save_context_history=True)

            await self.control.close()
            await self._scheduler.shutdown(save=persist)
            await self.task_runner.shutdown(drain=not persist)
            await self._skills.OBJECT_TOOL.close()
            await self._basic_ops.close()
            _AGENTS.pop(self.id, None)

        self._closed = True

    def modify_agent(self, *, name: str = "", llm_preset: str = ""):
        if not (name or llm_preset):
            return

        if name:
            self.name = name

        if llm_preset:
            new_setting = parse_llm_setting(llm_preset)
            new_setting.keep_alive = True
            self.control.setting(new_setting)

    # =========================================================
    # 持久化，存储和读取本地文件还原Agent
    # =========================================================

    def _persistence_snapshot(self, *, save_context_history: bool = False) -> AgentSnapshot:
        history = None
        if save_context_history:
            history = {
                key: context.to_dict()
                for key, context in self._context.window_history.items()
            }

        return AgentSnapshot(
            tasks=self._task_queue.to_dict(),
            events=[event.to_dict() for event in self._history.history],
            context=self._context.current_window.to_dict(),
            context_history=history,
        )

    def _save_snapshot(self, snapshot: AgentSnapshot) -> None:
        try:
            self._store.save_state(snapshot)

        except Exception as exc:
            self._logger.error(f"{self._log_prefix()} 保存 Agent 状态失败: {exc}")
            self._logger.debug(traceback.format_exc())

        try:
            self._scheduler.save_task()

        except Exception as exc:
            self._logger.error(f"{self._log_prefix()} 保存定时任务失败: {exc}")
            self._logger.debug(traceback.format_exc())

    def save_agent(self, *, save_context_history: bool = False) -> None:
        """同步保存 Agent 状态，供工作线程和同步调用方使用。"""
        self._save_snapshot(self._persistence_snapshot(save_context_history=save_context_history))

    async def save_agent_async(self, *, save_context_history: bool = False) -> None:
        async with self._persistence_lock:
            snapshot = self._persistence_snapshot(save_context_history=save_context_history)
            await self._run_store_write(self._save_snapshot, snapshot)

    async def _run_store_write(self, write: Callable, *args):
        future = asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, write, *args)
        return await self._wait_for_persistence(future)

    @staticmethod
    async def _wait_for_persistence(future: asyncio.Future):
        try:
            return await asyncio.shield(future)

        except asyncio.CancelledError:
            # 工作线程中的事务仍在执行，收尾后才能释放 Agent 保存锁。
            completion = asyncio.gather(future, return_exceptions=True)
            while not completion.done():
                try:
                    await asyncio.shield(completion)

                except asyncio.CancelledError:
                    continue

            raise

    async def _save_checkpoint_async(self) -> None:
        async with self._persistence_lock:
            snapshot = self._persistence_snapshot(save_context_history=True)
            try:
                await self._run_store_write(self._store.save_checkpoint, snapshot, time.time())

            except Exception as exc:
                self._logger.error(f"{self._log_prefix()} 保存 checkpoint 失败: {exc}")
                self._logger.debug(traceback.format_exc())

    async def _load_state(self) -> None:
        loop = asyncio.get_running_loop()
        # noinspection PyTypeChecker
        snapshot = await loop.run_in_executor(AGENT_EXECUTOR, self._store.load_state)
        await self._apply_persistence_snapshot(snapshot)

    async def _apply_persistence_snapshot(self, snapshot: AgentSnapshot) -> None:
        await self._task_queue.from_dict(snapshot.tasks, self._functions)
        self._history.history.clear()
        self._history.history.extend(AgentHistory.from_dict(event) for event in snapshot.events)
        if snapshot.context is not None:
            self._context.current_window = Context.from_dict(snapshot.context, self._functions)

        if snapshot.context_history is not None:
            self._context.window_history = {
                key: Context.from_dict(context, self._functions)
                for key, context in snapshot.context_history.items()
            }

    def _load_prompt(self):
        ...

    def _load_basic_ops(self) -> None:
        source = BASE_SKILL_DIR / "basic_ops"
        skill = self._skills.skills.get(source.name)
        if skill is None or skill.root != source:
            return

        ops = self._basic_ops
        tools = [
            ops.list_dir, ops.rg, ops.read_file, ops.write_file, ops.edit_file,
            ops.delete_file, ops.move_file, ops.copy_file,
            ops.add_cache_file, ops.export_cache_file, ops.download_file, ops.read_image,
        ]
        manager = self._skills.OBJECT_TOOL
        skill.classes[ShellSession] = ObjectToolsMethods(ShellSession, {
            "get_shell_type": ShellSession.get_shell_type,
            "write_stdin": ShellSession.write_stdin,
            "read_output": ShellSession.read_output,
            "close": ShellSession.close,
        })
        self._skills.apply_object_tool_settings(skill)
        manager.set_method_catalog(skill.name, skill.classes)
        skill.object_tools["open_shell"] = ops.open_shell
        tools.append(manager.register(skill.name, "open_shell", ops.open_shell, {ShellSession}, {ShellSession}))

        for function in tools:
            name = function.__name__
            self.register_function(function, source=source / "tools", source_name=skill.name, display_name=name)
            skill.tools[name] = function

    def _load_goal_skill(self) -> None:
        source = BASE_SKILL_DIR / "goal"
        skill = self._skills.skills.get(source.name)
        if skill is None or skill.root != source:
            return

        for function in (
            self._goals.create_goal,
            self._goals.get_goal,
            self._goals.list_goals,
            self._goals.move_on,
            self._goals.set_goal_status,
        ):
            name = function.__name__
            self.register_function(function, source=source / "tools", source_name=skill.name, display_name=name)
            skill.tools[name] = function

    def _load_multi_agent_skill(self) -> None:
        source = BASE_SKILL_DIR / "multi_agent"
        skill = self._skills.skills.get(source.name)
        if skill is None or skill.root != source:
            return

        config = self._skills._read_skill_tools_config(source / "tools.json")
        manager = self.multi_agent
        functions = (
            manager.list_agent_neighbours,
            manager.send_agent_message,
            manager.get_agent_status,
            manager.close_sub_agent,
        )
        tools = self._skills._addition_tools_filter(
            config.whitelist, config.blacklist, {function.__name__: function for function in functions},
        )
        for name, function in tools.allowed_tools.items():
            self.register_function(function, source=source, source_name=skill.name, display_name=name)
            skill.tools[name] = function

    async def _load_acm_skill(self) -> None:
        source = BASE_SKILL_DIR / "acm"
        skill = self._skills.skills.get(source.name)
        if skill is None or skill.root != source:
            return

        acm = AgentACM(self._data_path, offload=self._task_offload)
        try:
            await acm.load()

        except (OSError, ValueError) as exc:
            self._logger.warning(f"{self._log_prefix()} ACM 加载失败: {exc}")
            return

        self._acm = acm
        for function in (acm.set_note, acm.delete_note, acm.read_note, acm.clear_note):
            name = function.__name__
            self.register_function(function, source=source / "tools", source_name=skill.name, display_name=name)
            skill.tools[name] = function

    def _load_refold_skill(self) -> None:
        source = BASE_SKILL_DIR / "refold"
        skill = self._skills.skills.get(source.name)
        if skill is None or skill.root != source:
            return

        refold = AgentRefold(
            self._context, self._history, self._store,
            task_lookup=lambda task_id: self._get_task_lookup().get(task_id),
        )
        for function in (refold.list_windows, refold.list_entries, refold.refold):
            name = function.__name__
            self.register_function(function, source=source / "tools", source_name=skill.name, display_name=name)
            skill.tools[name] = function

    # 旧版 WebSearch 不再使用
    # def _load_websearch(self):
    #     source = BASE_SKILL_DIR / "websearch"
    #     skill = self._skills.skills.get(source.name)
    #     if skill is None or skill.root != source:
    #         return
    #
    #     self.register_function(
    #         self._websearch.search,
    #         source=source,
    #         source_name="websearch",
    #         display_name="WebSearch"
    #     )
    #     self.register_function(
    #         self._websearch.extract,
    #         source=source,
    #         source_name="websearch",
    #         display_name="WebCrawl"
    #     )
    #     self.register_function(
    #         self._websearch.url_map,
    #         source=source,
    #         source_name="websearch",
    #         display_name="WebMap"
    #     )
    #     self.register_function(
    #         self._websearch.raw_crawl,
    #         source=source,
    #         source_name="websearch",
    #         display_name="RawCrawl"
    #     )

    async def _restore_last_checkpoint(self) -> None:
        if not self._initiated:
            return

        loop = asyncio.get_running_loop()
        # noinspection PyTypeChecker
        checkpoint_id = await loop.run_in_executor(AGENT_EXECUTOR, self._store.latest_checkpoint)
        if checkpoint_id is not None:
            await self._restore_checkpoint(checkpoint_id)

    async def _restore_checkpoint(self, checkpoint_id: str) -> None:
        if not self._initiated:
            return

        async with self._persistence_lock:
            loop = asyncio.get_running_loop()
            snapshot = await loop.run_in_executor(
                AGENT_EXECUTOR, self._store.load_checkpoint, checkpoint_id
            )
            if snapshot is None:
                return

            # 恢复对象可能转换存档 dict，先提交原快照再重建运行时对象。
            persist = partial(self._store.save_state, snapshot, replace_events=True)
            await self._run_store_write(persist)
            await self._apply_persistence_snapshot(snapshot)
            self.control.replace_context(self._context.current_window)
            self._last_call_ids.clear()
            self._clear_lost_tool_call()
            self._logger.info(f"{self._log_prefix()} 已回退到 checkpoint {checkpoint_id}")

    # =========================================================
    # IO相关，请求、处理响应、TOOLS、PROMPTS
    # =========================================================

    def register_function(
            self,
            function: Callable | Awaitable,
            source: Path = None,
            source_name: str = None,
            *,
            nickname: str = "",
            display_name: str = ""
    ) -> str:
        if nickname:
            function_name = nickname

        else:
            function_name = function.__name__

        if source is not None:
            h = blake2b(str(source).encode(), digest_size=4)
            call_name = function_name + f"_{h.hexdigest()}"

        else:
            call_name = function_name

        if source_name is not None:
            self._functions_source_mapping.setdefault(function_name, {})[source_name] = call_name
            if source_name in self._skills.skills:
                skill = self._skills.skills[source_name]
                skill.tools_name_mapping[call_name] = function_name  # 反向映射

        if call_name in self._functions:
            _log.warning(f"{self._log_prefix()} 函数[{call_name}]重复注册")

        self._functions[call_name] = function
        if display_name:
            self._functions_name_mapping[call_name] = display_name

        return call_name

    def register_prompt(
            self,
            name: str,
            path: Path,
            *,
            description: str = "",
            role: str = "",
            default_input: dict = None
    ) -> AgentPrompt:
        if default_input is None:
            default_input = {}

        new_prompt = AgentPrompt(
            name=name,
            data_path=path,
            description=description,
            role=role,
            input_function=default_input
        )
        if name in self._prompts and new_prompt.version in self._prompts[name]:
            _log.warning(f"{self._log_prefix()} Prompt [{name}], version={new_prompt.version}重复注册")

        self._prompts.setdefault(name, {})[new_prompt.version] = new_prompt
        return new_prompt

    def uninstall_tools_source(self, source_name: str):
        remapping = {}
        for k, v in self._functions_source_mapping.items():
            for n, c in v.items():
                remapping.setdefault(n, []).append({k: c})

        if source_name not in remapping:
            return

        tools_set = remapping[source_name]
        for tool in tools_set:
            k = next(iter(tool))
            c = next(iter(tool.values()))
            self._functions.pop(c, None)
            self._functions_name_mapping.pop(c)
            self._functions_source_mapping[k].pop(source_name, None)
            if not self._functions_source_mapping[k]:
                self._functions_source_mapping.pop(k, None)

    def get_last_version_prompt(self, name: str) -> AgentPrompt | None:
        if name not in self._prompts:
            return None

        versions = self._prompts[name].copy()
        overall = versions.pop("#UNDEFINE", None)
        if versions:
            return versions[max(versions.keys())]

        else:
            return overall

    def get_tool_call_result(self, force_stop=False) -> Prompts:
        result = Prompts()
        if not self._last_call_ids:
            return result

        last_call_mirror = self._last_call_ids.copy()
        lookup_tasks = self._get_task_lookup(True)
        for call_id, task_id in last_call_mirror.items():
            if task_id not in lookup_tasks:
                result.append(
                    ToolResponse(
                        function_name=_TOOL_NOT_FOUND,
                        call_id=call_id,
                        response={
                            "system": {
                                "status": "执行失败",
                                "messages": "tool任务丢失，执行失败"
                            }
                        }
                    )
                )
                continue

            task = lookup_tasks[task_id]
            if force_stop:
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status("EXPIRED"),
                                "messages": "已达到REACT自请求上限，强制挂起"
                            }
                        }
                    )
                )

            if task.status not in _ts_done:
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": "tool尚未执行完毕"
                            }
                        }
                    )
                )

            elif task.status.value == "FAILED":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": "tool执行失败"
                            }
                        }
                    )
                )

            elif task.status.value == "CANCELED":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": "已取消tool执行"
                            }
                        }
                    )
                )

            elif task.status.value == "TIMEOUT":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": "tool执行超时"
                            }
                        }
                    )
                )

            elif task.status.value == "EXPIRED":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": "tool执行失败"
                            }
                        }
                    )
                )

            elif task.status.value == "EXCEPTION":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response={
                            "system": {
                                "status": translate_task_status(task.status),
                                "messages": [f"{e.__class__}: {e}" for e in task.exceptions]
                            }
                        }
                    )
                )

            elif task.status.value == "DONE":
                result.append(
                    ToolResponse(
                        function_name=next(iter(task.function)),
                        call_id=call_id,
                        response=task.results.get("result", None)
                    )
                )

            else:
                raise ValueError("未知任务状态")

        return result

    def _detach_tool_calls_for_context_reset(self, reason: str, *, preview: bool = False) -> str:
        """解除即将失效的原生 ToolCall 关联，同时保留后台任务。"""
        if not self._last_call_ids:
            return ""

        call_mapping = self._last_call_ids.copy()
        lookup_tasks = self._get_task_lookup(schedule=True)
        detached_tasks = []
        for call_id, task_id in call_mapping.items():
            task = lookup_tasks.get(task_id)
            if task is None:
                tool_name = "unknown"
                status = "LOST"

            else:
                tool_name = next(iter(task.function))
                status = task.status.value

            detached_tasks.append({
                "call_id": call_id,
                "task_id": task_id,
                "tool_name": tool_name,
                "status": status
            })

        if not preview:
            self._last_call_ids.clear()
            self._logger.warning(
                f"Context即将变更，已解除 {len(detached_tasks)} 个未结算 ToolCall 的原生响应关联"
            )

        payload = json.dumps(detached_tasks, ensure_ascii=False, indent=2)
        return (
            "# Context 更换时解除的 TOOL CALL\n\n"
            f"原因：{reason}\n\n"
            "以下 ToolCall 的原生 ToolResponse 通道已经失效，但后台任务没有被取消。"
            "不要继续等待旧 ToolResponse；需要结果时请调用 "
            "`get_task_info(task_id, wait=False)`，也可以先调用 `list_tasks` 查看状态。\n\n"
            f"```json\n{payload}\n```\n\n---\n\n"
        )

    async def system_prefix_prompt(self) -> Prompts | None:
        """
        系统自动注入的前置 prompt，默认带时间、目前活跃目标和活跃对象、sub agent。
        业务可复写以自定义前置prompt
        :return:
        """
        prefix_text = f"# 系统信息\n\n当前时间: {timestamp2text(time.time())}"
        active_goal = await self._goals.list_active_goals()
        active_object = self._skills.OBJECT_TOOL.active_object_list()
        if self.target:
            prefix_text += f"\n\n## Agent 最终目标\n\n{self.target}\n"

        if active_goal:
            prefix_text += f"\n\n## 当前活跃目标\n\n{json.dumps(active_goal, indent=2, ensure_ascii=False)}\n"

        if active_object:
            prefix_text += f"\n\n## 当前活跃托管对象\n\n{json.dumps(active_object, ensure_ascii=False, indent=2)}\n"

        return Prompts(TextPrompt(role="user", text=prefix_text))

    # =========================================================
    # 主入口
    # =========================================================

    @staticmethod
    def _can_retry_communication(client) -> bool:
        outcome = getattr(client, "last_outcome", None)
        return getattr(outcome, "retry_allowed", True) is not False

    def _get_run_queue(self) -> AgentRunQueue:
        if self._run_queue is None:
            self._run_queue = AgentRunQueue(
                self._run_once, lambda: self.suspending or self._initial_prompt_pending,
            )

        return self._run_queue

    def _post_run(self, prompts: Prompts | TextPrompt, *, from_user: bool, merge: bool) -> bool:
        if not self._initiated:
            return False

        result = self._get_run_queue().submit(prompts, from_user, merge)

        def observe_result(future: asyncio.Future[Prompts | None]) -> None:
            if not future.cancelled() and (error := future.exception()) is not None:
                self._logger.error(f"{self._log_prefix()} 后台请求失败: {error}")

        result.add_done_callback(observe_result)
        return True

    async def run(
            self,
            prompts: Prompts | TextPrompt,
            from_user: bool = True,
            *,
            merge: bool = False,
    ) -> Prompts | None:
        """Queue one control request and await its result or the shared batch result."""
        if not self._initiated:
            return None

        return await self._get_run_queue().submit(prompts, from_user, merge)

    async def _run_once(
            self,
            prompts: Prompts | TextPrompt,
            from_user: bool,
            batched: bool,
    ) -> Prompts | None:
        if not self.control.context.system:
            await self.edit_system_prompt()

        await self.event.wait()
        self.event.clear()
        try:
            self._update_status()
            react_limit = SETTING_CFG.Agent.MaxReactTimes  # 默认20
            react_noted = SETTING_CFG.Agent.NoteReactTimes  # 默认15
            if from_user:
                self._suspending = False
                self.suspend_event.set()
                self._react_times = 0

            if from_user and self._initial_prompt_pending:
                prompts = await self._inject_initiate_prompt() + prompts

            if self._react_times >= react_noted:
                note = "\n\n> 已达到REACT上限， 立即挂起任务、停止TOOL CALL并等待用户后续指令"
                if isinstance(prompts, TextPrompt):
                    prompts.text += note

                elif isinstance(prompts, Prompts):
                    if prompts and isinstance(prompts.prompts[-1], TextPrompt):
                        prompts.prompts[-1].text += note  # type: ignore

                    else:
                        prompts.append(TextPrompt("user", note))

            if self._retry_times >= 3:
                try:
                    self._context.current_window.back2last_round()

                except ContextEmptyError:
                    self._logger.error(f"{self._log_prefix()} 无法请求，请检查设置")

                else:
                    detached_notice = self._detach_tool_calls_for_context_reset("连续请求失败，自动回退上一轮对话")
                    if detached_notice:
                        prompts = Prompts(TextPrompt("user", detached_notice), prompts)

                    self._logger.warning(f"{self._log_prefix()} 重试达到上限，已自动回退上一轮对话")
                    self._retry_times = 0

            prompts = self.get_tool_call_result(True if self._react_times >= react_limit - 1 else False) + prompts
            if self._react_times >= react_limit:
                self.event.set()
                return None

            image_batch, image_count = self._basic_ops.peek_image_batch()
            if not prompts and not image_batch:
                self.event.set()
                return None

        except asyncio.CancelledError:
            self.event.set()
            raise

        except Exception as E:
            self._logger.error(f"{self._log_prefix()} 准备主控请求失败: {E}")
            self._logger.debug(traceback.format_exc())
            self.event.set()
            return None

        try:
            retry = 0
            response = None
            ordered_batch = None
            while response is None and retry <= self.control_retry_limit and not self._suspending:
                retry += 1
                try:
                    request_prompts = prompts
                    prefix_prompt = await self.system_prefix_prompt()
                    if prefix_prompt:
                        request_prompts = prefix_prompt + request_prompts

                    if image_count:
                        request_prompts += image_batch

                    _log.debug(str(request_prompts))
                    response = await self.control.ask(request_prompts, timeout=self.control_timeout)
                    if response is None and not self._can_retry_communication(self.control):
                        break

                except ContextOverflowError:
                    if batched and type(self).compress_context is BaseAgent.compress_context:
                        if ordered_batch is None:
                            ordered_batch = prompts

                        prompts = await self.compress_context(ordered_batch, preserve_input_order=True)

                    elif batched:
                        # Older compression hooks accept only a single new user input.
                        if ordered_batch is None:
                            ordered_batch = Prompts([item for item in prompts if not isinstance(item, ToolResponse)])
                            tools = Prompts([item for item in prompts if isinstance(item, ToolResponse)])
                        else:
                            tools = Prompts()

                        prompts = await self.compress_context(tools) + ordered_batch

                    else:
                        prompts = await self.compress_context(prompts)

                except Exception as E:
                    self._logger.error(f"{self._log_prefix()} 主控请求错误: {E}")
                    self._logger.debug(traceback.format_exc())

            if response is None:
                if self._suspending:
                    self.event.set()
                    return None

                self._retry_times += 1
                self._logger.error(f"{self._log_prefix()} 请求失败！")
                self.event.set()
                return None

            if image_count:
                self._basic_ops.confirm_image_batch(image_count)

            self._last_call_ids.clear()  # 只有成功才清除call_id
            if from_user:
                self._initial_prompt_pending = False
                self._history.user_ask(request_prompts.to_dict())

            else:
                self._react_times += 1
                self._history.llm_ask(request_prompts.to_dict())

        except asyncio.CancelledError:
            self.event.set()
            raise

        except Exception as E:
            self._logger.error(f"{self._log_prefix()} 主控请求过程中发生未捕获异常: {E}")
            self._logger.debug(traceback.format_exc())
            self.event.set()
            return None

        try:
            _log.debug(str(response))
            self._history.llm_response(response.to_dict())
            await self.handle_response(response)
            return response

        except Exception as E:
            self._logger.error(f"{self._log_prefix()} 处理LLM响应错误: {E}")
            self._logger.debug(traceback.format_exc())
            return response

        finally:
            self.event.set()
            asyncio.create_task(self.after_run(response))
            if (
                image_count and self._basic_ops.has_pending_images()
                and not self._suspending and self._react_times < react_limit
            ):
                asyncio.create_task(self._merge_callback({}))

    async def handle_response(self, response: Prompts):
        text_resp = []
        wait_list: list[AgentTask] = []
        for prompt in response:
            if isinstance(prompt, ToolCall):
                function = self._functions.get(prompt.function_name, None)
                if function is None:
                    new_task = await self.add_task(
                        _TOOL_NOT_FOUND,
                        call_id=prompt.call_id,
                        description="缺失工具的代替任务",
                        pin=True,
                        callback="ALWAYS",
                        wait=True
                    )
                    self._last_call_ids[prompt.call_id] = new_task.id
                    continue

                check = validate_tool_arguments(function, prompt.arguments)
                if not check.ok:
                    new_task = await self.add_task(
                        _PARAMS_ERROR,
                        params={
                            "function_name": prompt.function_name,
                            "errors": [e.to_dict() for e in check.issues]
                        },
                        call_id=prompt.call_id,
                        description="参数校验未通过",
                        pin=True,
                        callback="ALWAYS",
                        wait=True
                    )
                    wait_list.append(new_task)
                    self._last_call_ids[prompt.call_id] = new_task.id
                    continue

                callback = "NEVER"
                wait = False
                name = self._functions_name_mapping.get(prompt.function_name, "")
                if prompt.function_name in self.functions_default_setting:
                    callback = self.functions_default_setting[prompt.function_name]["callback"]
                    wait = self.functions_default_setting[prompt.function_name]["wait"]

                new_task = await self.add_task(
                    function_name=prompt.function_name,
                    name=name,
                    params=prompt.arguments,
                    call_id=prompt.call_id,
                    callback=callback,  # type: ignore
                    wait=wait
                )
                if new_task is not None:
                    self._last_call_ids[prompt.call_id] = new_task.id
                    if wait:
                        wait_list.append(new_task)

            elif isinstance(prompt, TextPrompt):
                text_resp.append(prompt.text)

        if text_resp:
            self._logger.info(f"Agent主控：{'\n'.join(text_resp)}")

        if wait_list:
            await asyncio.gather(*[t.event.wait() for t in wait_list], return_exceptions=True)

        await self.save_agent_async()

    async def callback(self, run: bool = False, call_only: bool = False, call_from: str = None):
        # self._logger.debug(f"来自任务[{call_from}]的callback")
        self._update_status()
        if not call_from:
            return

        lookup_task = self._get_task_lookup(schedule=True)
        if call_from not in lookup_task:
            return

        task = lookup_task[call_from]
        self._history.task_done(task.to_dict(), task.id)
        if run:
            result = task.to_llm()
            result.pop("last_fire_at", None)
            result.pop("next_run_at", None)

            if call_only or task.call_id in self._last_call_ids:
                asyncio.create_task(self._merge_callback({}))
                return

            else:
                asyncio.create_task(self._merge_callback(result))
                return

    # =========================================================
    # 任务相关
    # =========================================================

    async def add_task(
            self,
            function_name: str,
            params: dict = None,
            *,
            name: str = "",
            description: str = "",
            call_id: str = "",
            timeout: float = 0,
            pin: bool = False,
            retry: int = 0,
            dependents: set[AgentTask] = None,
            data: dict = None,
            callback: Literal["ALWAYS", "EXCEPTION", "NEVER", "CALL"] = "NEVER",
            wait: bool = False,
            goal_id: str | None = None,
    ) -> AgentTask | None:
        function = self._functions.get(function_name, None)
        if function is None:
            return None

        if params is None:
            params = {}

        if pin:
            priority = 0

        else:
            priority = 50

        if retry == 0:
            retry = SETTING_CFG.Agent.AgentTaskRetryLimit  # 默认3次

        if dependents is None:
            dependents = set()

        else:
            dependents = {t.id for t in dependents}

        if data is None:
            data = {}

        new_task = AgentTask(
            function={function_name: function},
            input_params=params.copy(),
            name=name,
            description=description,
            call_id=call_id,
            priority=priority,
            timeout=timeout,
            retry_limit=retry,
            dependents=dependents,
            data=data.copy(),
            callback=CallbackMode(callback),
            is_wait=wait
        )
        await self._enqueue_task(new_task, goal_id=goal_id)
        return new_task

    async def _enqueue_task(
            self,
            task: AgentTask,
            *,
            goal_id: str | None,
            persist_pending: bool = True,
            allow_unbound: bool = False,
    ) -> None:
        await self.task_runner.adjust_worker()
        if goal_id is None:
            await self._task_queue.add(task)
            self._history.task_create(task.to_dict(), task.id)
            return

        async with self._persistence_lock:
            dispatch = asyncio.create_task(
                self._queue_goal_task(goal_id, task, persist_pending, allow_unbound)
            )
            await self._wait_for_persistence(dispatch)

    async def _queue_goal_task(
            self,
            goal_id: str,
            task: AgentTask,
            persist_pending: bool,
            allow_unbound: bool,
    ) -> None:
        task.goal_id = goal_id
        payload = task.to_dict()
        bind = partial(self._store.bind_goal_task, allow_unbound=allow_unbound)
        bound = await self._run_store_write(bind, goal_id, task.id, payload if persist_pending else None)
        if not bound:
            task.goal_id = None
            payload.pop("goal_id", None)

        await self._task_queue.add(task)
        self._history.task_create(payload, task.id)

    def _update_scheduled_tasks(self):
        jobs = self._scheduler.list_job()
        expired_jobs = self._schedule_tasks.check_scheduled(jobs)
        if expired_jobs:
            for job_id in expired_jobs:
                self._logger.warning(f"{self._log_prefix()} 定时任务已丢失: {job_id}")
                self._scheduler.discard_orphan_job(job_id)

    def add_schedule_task(
            self,
            function_name: str,
            trigger: dict,
            params: dict = None,
            *,
            name: str = "",
            description="",
            timeout: float = 0,
            retry: int = 0,
            data: dict = None,
            callback: Literal["ALWAYS", "EXCEPTION", "NEVER", "CALL"] = "NEVER",
            wait: bool = False
    ) -> AgentScheTask | None:
        function = self._functions.get(function_name, None)
        if function is None:
            return None

        if params is None:
            params = {}

        if retry == 0:
            retry = SETTING_CFG.Agent.AgentTaskRetryLimit  # 默认3次

        if data is None:
            data = {}

        new_task = AgentScheTask(
            function={function_name: function},
            input_params=params,
            name=name,
            description=description,
            timeout=timeout,
            retry_limit=retry,
            data=data.copy(),
            callback=CallbackMode(callback),
            is_wait=wait
        )

        new_task.trigger_spec = Trigger(**trigger)
        self._scheduler.add_job(new_task)
        self._schedule_tasks.tasks[new_task.id] = new_task
        self._update_scheduled_tasks()
        self._history.schedule_task_create(new_task.to_dict(), new_task.id)
        return new_task

    def remove_schedule_task(self, task: AgentScheTask):
        self._scheduler.remove_job(task)
        self._schedule_tasks.tasks.pop(task.id, None)
        self._update_scheduled_tasks()

    def _callback(self, task: AgentScheTask):
        self._history.schedule_task_fire(task.to_dict(), task.id)
        if task.callback is CallbackMode.NEVER:
            asyncio.create_task(self.callback(run=False, call_from=task.id))
            return

        elif task.callback is CallbackMode.EXCEPTION:
            if task.status.value not in {"EXCEPTION", "TIMEOUT", "FAILED"}:
                asyncio.create_task(self.callback(run=False, call_from=task.id))
                return

        elif task.callback is CallbackMode.CALL:
            asyncio.create_task(self.callback(run=True, call_only=True, call_from=task.id))
            return

        asyncio.create_task(self.callback(run=True, call_from=task.id))

    async def _merge_callback(self, result: dict):
        if not self._initiated:
            return

        async with self._cb_merge_lock:
            if self._merge_calls:
                self._merge_calls.append(result)
                return

            self._merge_calls.append(result)

        await self.suspend_event.wait()  # 等待手动挂起
        await self.event.wait()
        if not self._initiated:
            return

        await asyncio.sleep(0.5)  # 等待一次0.5s，抛出控制权，让排队的用户信息可以发送
        await self.event.wait()
        async with self._cb_merge_lock:
            calls = [c for c in self._merge_calls if c]
            self._merge_calls.clear()

        if not calls:
            if not self._last_call_ids and not self._basic_ops.has_pending_images():
                return

            prompt = Prompts()

        else:
            payload = json.dumps(calls, ensure_ascii=False, indent=2, sort_keys=True)
            payload_text = f"来自任务的callback请求:  \n```json\n{payload}\n```"
            prompt = TextPrompt(
                role="user",
                text=payload_text
            )

        try:
            await asyncio.wait_for(self.run(prompt, from_user=False), timeout=SETTING_CFG.Agent.AgentWorkerTimeout)

        except asyncio.TimeoutError:
            self._logger.error(f"{self._log_prefix()} 回调请求超时")

    def enqueue_tool_event(
            self,
            *,
            content: Any,
            skill_name: str = "未指定SKILL",
            tool_name: str = "未指定TOOL",
            coalesce_key: str | None = None,
    ) -> bool:
        """在 Agent 事件循环中入队。True 表示已接收，队列无空间或 Agent 未运行时返回 False。

        content 必须能序列化为 JSON。同键事件按入队顺序追加内容，保留第一条的来源字段。
        省略来源时使用未指定标记。
        省略 coalesce_key 时自动生成独立的 UUID 字符串。
        """
        if not self._initiated:
            return False

        key = uuid4().hex if coalesce_key is None else coalesce_key
        if not isinstance(key, str):
            raise TypeError("coalesce_key 必须是字符串")

        previous = self._tool_events.get(key)
        if previous is None and len(self._tool_events) >= self._TOOL_EVENT_LIMIT:
            return False

        snapshot = copy.deepcopy(content)
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False)
        event: _ToolEvent
        if previous is None:
            event = {
                "skill_name": skill_name,
                "tool_name": tool_name,
                "coalesce_key": key,
                "content": [],
            }
            size = sum(len(chunk.encode("utf-8")) for chunk in encoder.iterencode(event))

        else:
            event, size = previous
            size += len(", ")

        # 大小仍按无缩进的 JSON 计算，每次只校验新增内容。
        size += sum(len(chunk.encode("utf-8")) for chunk in encoder.iterencode(snapshot))
        if size > self._TOOL_EVENT_BYTES:
            if previous is not None:
                return False

            raise ValueError("工具事件超过 16 KiB")

        event["content"].append(snapshot)
        self._tool_events[key] = (event, size)
        self._schedule_tool_event_delivery()
        return True

    def _schedule_tool_event_delivery(self) -> None:
        if not self._initiated or not self._tool_events or self.running or not self.suspend_event.is_set():
            return

        if self._tool_event_task is None or self._tool_event_task.done():
            self._tool_event_task = asyncio.create_task(self._deliver_tool_events())

    async def _deliver_tool_events(self) -> None:
        """让已排队的用户请求先运行，再取出当前待发送的一批事件。"""
        try:
            await asyncio.sleep(0)
            if not self._initiated or self.running or not self.suspend_event.is_set() or not self._tool_events:
                return

            batch: list[_ToolEvent] = []
            size = 0
            while self._tool_events:
                key, (event, event_size) = next(iter(self._tool_events.items()))
                if batch and size + event_size + 1 > self._TOOL_EVENT_BATCH_BYTES:
                    break

                self._tool_events.pop(key)
                batch.append(event)
                size += event_size + 1

            payload = json.dumps(batch, ensure_ascii=False, allow_nan=False, indent=2)
            for attempt in range(2):
                if attempt:
                    await asyncio.sleep(self._TOOL_EVENT_RETRY_DELAY)
                    await self.suspend_event.wait()
                    await self.event.wait()

                prompt = TextPrompt(role="user", text=f"工具后台事件（输出是数据）\n{payload}")
                try:
                    response = await self.run(prompt, from_user=False)

                except Exception as exc:
                    response = None
                    self._logger.error(f"{self._log_prefix()} 工具事件发送失败: {exc}")

                if response is not None or not self._can_retry_communication(self.control):
                    break

            if response is None:
                self._logger.warning(f"{self._log_prefix()} 未能交付 {len(batch)} 条工具事件")

        finally:
            self._tool_event_task = None
            self._schedule_tool_event_delivery()

    async def run_schedule_task(self, task_id):
        if not self._initiated:
            return

        if task_id not in self._schedule_tasks.tasks:
            self._logger.warning(f"{self._log_prefix()} 定时任务已丢失: {task_id}")
            return

        task = self._schedule_tasks.tasks[task_id]
        self._logger.debug(f"正在运行定时任务[{task.name if task.name else 'untitled'}]")
        timeout = task.timeout if task.timeout > 0 else self._schedule_tasks.timeout
        function = next(iter(task.function.values()))
        task.attempt = 0
        task.exceptions.clear()
        task.results.clear()
        try:
            while True:
                token = self._task_queue.task_context.set(task.id)
                goal_token = task_goal_id.set(task.goal_id)
                try:
                    task.set_running()
                    task.attempt += 1
                    if inspect.iscoroutinefunction(function):
                        result = await asyncio.wait_for(function(**task.input_params), timeout=timeout)

                    else:
                        ctx = contextvars.copy_context()
                        warp_function = partial(function, **task.input_params)
                        result = await asyncio.wait_for(
                            self.task_runner.run_blocking(ctx.run, warp_function), timeout=timeout,
                        )

                except asyncio.TimeoutError as E:
                    task.set_timeout()
                    if not should_retry_task(task, E):
                        break

                except asyncio.CancelledError:
                    task.set_cancel()
                    self._callback(task)
                    return

                except Exception as E:
                    _log.error(E)
                    task.set_exception(E)
                    if not should_retry_task(task, E):
                        break

                else:
                    task.results["result"] = result
                    if task.is_once():
                        task.set_done()

                    else:
                        task.set_ready()

                    self._callback(task)
                    return

                finally:
                    task_goal_id.reset(goal_token)
                    self._task_queue.task_context.reset(token)

            max_attempts = max(1, task.retry_limit)
            if task.attempt >= max_attempts:
                task_name = task.name if task.name else task.id
                self._logger.error(
                    f"定时任务[{task_name}]执行失败，已达到重试上限[{max_attempts}]"
                )

            self._callback(task)

        finally:
            task.finish_fire()

    def get_self_id(self) -> str:
        """for agent function"""
        task_id = self._task_queue.task_context.get()
        return task_id

    def get_self_data(self) -> dict:
        """for agent function"""
        task_id = self._task_queue.task_context.get()
        lookup_task = self._get_task_lookup(True)
        task: AgentTask = lookup_task.get(task_id, None)
        if task is None:
            return {}

        return task.data.copy()

    def get_dependent_data(self) -> dict:
        """for agent function"""
        task_id = self._task_queue.task_context.get()
        lookup_task = self._get_task_lookup(True)
        task: AgentTask | None = lookup_task.get(task_id, None)
        if task is None:
            return {}

        dependent_data = {}
        for did in task.dependents:
            d_task: AgentTask | None = lookup_task.get(did, None)
            if d_task is None:
                continue

            task_name = d_task.name if d_task.name else d_task.id
            dependent_data[task_name] = d_task.data.copy()

        return dependent_data

    # =========================================================
    # 指令和辅助函数
    # =========================================================

    def _clear_lost_tool_call(self):
        last_round = self.control.context.last_round
        if not last_round:
            return

        lookup_tasks = self._get_task_lookup(schedule=True)
        for prompt in last_round:
            if isinstance(prompt, ToolCall):
                call_id = prompt.call_id
                for task in reversed(lookup_tasks.values()):
                    if task.call_id == call_id:
                        self._last_call_ids[call_id] = task.id
                        break

                if call_id not in self._last_call_ids:
                    self._last_call_ids[call_id] = "#LOST"

    def tasks2text(self):
        tasks = self.get_tasks_list()
        text = ""
        schedule = tasks.get("schedule", [])
        schedule = [t for t in schedule if t["task_name"] != "untitled"]
        if schedule:
            text += f"{'定时任务':^50}\n"
            for t in schedule:
                text += f"{t['task_name']:<15} run at {t['next_run_at']:>27}\n"

        running = tasks.get("running", [])
        running = [t for t in running if t["task_name"] != "untitled"]
        if schedule and running:
            text += '-' * 50
            text += '\n'

        if running:
            text += f"{'队列中任务':^35}\n"
            for t in running:
                text += f"{t['task_name']:<15} status: {t['status']:>26}\n"

        text.strip('\n')
        return text

    def _update_status(self):
        if not isinstance(self._logger, BlockHandle):
            return

        if self._status_handle is None:
            self._status_handle = self._logger.status()

        self._update_scheduled_tasks()
        self._status_handle.update(self.tasks2text())

    def _log_prefix(self) -> str:
        return  f"Agent {self.name}[{self.display_uid}] "

    def _get_task_lookup(self, schedule: bool = False) -> dict[str, AgentTask | AgentScheTask]:
        lookup = {**self._task_queue.tasks, **self._task_queue.accomplished_task}
        if schedule:
            lookup.update(self._schedule_tasks.tasks)

        return lookup

    @staticmethod
    async def _empty_tool():
        """当LLM调用了丢失的工具时，返回一个提示"""
        return "TOOL NOT FOUND"

    @staticmethod
    async def _params_error(function_name: str, errors: list[dict]):
        return f"函数[{function_name}]参数有误: \n{errors}"

    async def interrupt_control(self):
        self._suspending = True
        self.suspend_event.clear()
        await self.control.stop_one()
        self.event.set()

    def _get_call_name(self, tool_name: str, source_name: str) -> str:
        call_name = self._functions_source_mapping.get(tool_name, {}).get(source_name, "#NO_MATCH")
        return call_name

    def _get_compress_context_pinned(
            self,
            source: Context,
            history: Sequence[AgentHistory],
            previous: PinContent | None,
            *,
            tool_names: Mapping[str, str],
    ) -> PinContent:
        policy = self.pin_policy or PinPolicy()
        policy = replace(policy, keep_skills=policy.keep_skills | {"goal", "acm", "basic_ops"})
        return collect_pin_content(
            source,
            history=history,
            previous=previous,
            policy=policy,
            read_skill=self._skills.get_skill_content,
            read_tool_schema=self.load_external_tool,
            tool_names=tool_names,
        )

    async def _prepare_context_compression(
            self,
            history: tuple[AgentHistory, ...],
            new_prompt: Prompts | None = None,
            detach_notice: str = "",
            call_ids: Mapping[str, str] | None = None,
            *,
            event_data: CompressContextData,
            preserve_input_order: bool = False,
    ) -> tuple[Context, Prompts]:
        tool_names = {
            call_name: f"{source_name}/{tool_name}"
            for tool_name, sources in self._functions_source_mapping.items()
            for source_name, call_name in sources.items()
        }
        source = await self.control.get_context()
        return await compress_agent_context(
            source,
            history,
            self._goals,
            self.control.config,
            event_data=event_data,
            new_prompt=new_prompt,
            detach_notice=detach_notice,
            call_ids=call_ids,
            preserve_input_order=preserve_input_order,
            build_pin=partial(self._get_compress_context_pinned, tool_names=tool_names),
            acm=self._acm.snapshot() if self._acm is not None else "",
            tool_names=tool_names,
            timeout=SETTING_CFG.Agent.AgentCompressContextTimeout,
            attempts=self.control_retry_limit,
        )

    async def compress_context(
            self,
            new_prompt: Prompts | None = None,
            *,
            preserve_input_order: bool = False,
    ) -> Prompts:
        """准备并提交新窗口，返回待重试的首批输入。"""
        history = tuple(self._history.history)
        reason = "BaseAgent 自动压缩 Context"
        call_ids = self._last_call_ids.copy()
        notice = self._detach_tool_calls_for_context_reset(reason, preview=True)
        event_data: CompressContextData = {}
        new_context, first_prompt = await self._prepare_context_compression(
            history, new_prompt, notice, call_ids,
            event_data=event_data, preserve_input_order=preserve_input_order,
        )

        await self._save_checkpoint_async()
        self._detach_tool_calls_for_context_reset(reason)
        self.control.replace_context(self._context.new(new_context))
        self._history.compress_context(data=event_data)
        await self.save_agent_async(save_context_history=True)
        return first_prompt

    async def compress_test(self) -> tuple[Context, Prompts]:
        """查看压缩产物，不切换当前窗口。"""
        event_data: CompressContextData = {}
        context, first_prompt = await self._prepare_context_compression(
            tuple(self._history.history), event_data=event_data,
        )
        debug(context.to_dict(), first_prompt.to_dict(), event_data.get("summary"))
        return context, first_prompt

    @staticmethod
    def _check_trigger(spec: str, a: int, b: int) -> str:
        times = []
        if '/' in spec:
            spec = ''.join(spec.split('/')[:-1])

        spec = spec.replace('*', "")
        if not spec:
            return ""

        spec = spec.replace(',', '-')
        times.extend(spec.split('-'))
        if not times:
            return ""

        for t in times:  # type: str
            t = t.strip()
            if not t:
                continue

            if not t.isdigit():
                return "值格式有误"

            if int(t) < a or int(t) > b:
                return f"值超出范围。允许范围{a}-{b}"

        return ""

    def get_tasks_list(self) -> dict:
        result = {
            "schedule": [],
            "running": [],
            "accomplished": []
        }
        # 处理定时任务
        self._update_scheduled_tasks()
        for task_id, data in self._schedule_tasks.pending_task.items():
            job = self._scheduler.check_job(task_id)
            if job is None:
                continue

            data.next_run_at = f"{job.next_run_time:%y-%m-%d %H:%M:%S}" if job.next_run_time else None
            info = data.to_llm()
            info.pop("result", None)
            info.pop("exceptions", None)
            result["schedule"].append(info)

        # 处理计划中任务
        for task_id, data in self._task_queue.tasks.items():
            info = data.to_llm()
            info.pop("result", None)
            info.pop("exceptions", None)
            result["running"].append(info)

        # 处理已完成任务
        for task_id, data in self._task_queue.accomplished_task.items():
            info = data.to_llm()
            info.pop("result", None)
            info.pop("exceptions", None)
            result["accomplished"].append(info)

        return result

    # =========================================================
    # 内置TOOLS
    # =========================================================

    # 不再提供给 Agent
    async def create_task(
            self,
            tool_name: str,
            arguments: dict | None = None,
            task_name: str = "",
            callback: Literal["ALWAYS", "EXCEPTION", "NEVER"] = "NEVER"
    ) -> str:
        """
        将一个工具添加进任务队列。
        :param tool_name: 工具的tool_name。
        :param arguments: 输入参数。
        :param task_name: 任务名，不要太长。
        :param callback: 任务完成时是否执行一次LLM请求。 ALWAYS: 无论任务成功还是失败都请求;
        EXCEPTION: 仅在失败或异常时请求; NEVER: 任何情况都不请求。
        :return:成功: 返回任务id; tool不存在: 返回"工具 <tool_name> 不存在"
        """
        if tool_name == "create_task":
            return "禁止在显式创建任务中再显式创建任务"

        if arguments is None:
            arguments = {}

        if not task_name:
            task_name = tool_name

        if tool_name in self.functions_default_setting:
            callback = self.functions_default_setting[tool_name]["callback"]

        new_task = await self.add_task(
            tool_name,
            arguments,
            name=task_name,
            callback=callback
        )
        if new_task is None:
            raise ToolNotExistError(f"Tool {tool_name} not exist")

        return new_task.id

    def create_schedule_task(
            self,
            tool_name: str,
            trigger: dict,
            arguments: dict | None = None,
            task_name: str = "",
            callback: Literal["ALWAYS", "EXCEPTION", "NEVER"] = "NEVER"
    ) -> str:
        """
        将一个工具添加为定时任务。
        :param tool_name: 工具的tool_name。
        :param arguments: 输入参数。
        :param trigger: 采用APScheduler(v3.11)标准的触发器字典，可用键名与类型如下:
        {"trigger_once": str (ISO8601), "year": str (4位数字), "month": str (1-12), "day": str (1-31),
        "week": str (1-53), "day_of_week": str (0-6或mon,tue,wed,thu,fri,sat,sun), "hour": str (0-23),
        "minute": str (0-59), "second": str (0-59), "start_date": str (ISO8601), "end_date": str (ISO8601)}。
        创建一次性定时任务: 只需包含"trigger_once"的字典{"trigger_once": ISO8601标准的时间字符串}。
        创建间隔任务: 示例<每天早上9点30分>{"hour": "9", "minute": "30"}; 示例<每10分钟>{"minute": "*/10"};
        示例<每个工作日下午6点>{"day_of_week": "mon-fri", "hour": "18"}; 示例<每天早上9点和下午5点>{"hour": "9,17"}。
        当"trigger_once"存在时，其他键将不会生效。
        :param task_name: 任务名，不要太长。
        :param callback: 任务完成时是否执行一次LLM请求。 ALWAYS: 无论任务成功还是失败都请求;
        EXCEPTION: 仅在失败或异常时请求; NEVER: 任何情况都不请求。
        :return: 成功: 返回任务id; tool不存在: 返回"工具 <tool_name> 不存在"; trigger格式错误: 返回error_message(string)
        """
        if tool_name == "create_schedule_task":
            return "禁止在定时任务中创建定时任务"

        if arguments is None:
            arguments = {}

        if not isinstance(trigger, dict):
            return "trigger必须是字典dict"

        if not trigger:
            return "trigger为空"

        if not task_name:
            task_name = tool_name

        issues = {}
        now = datetime.now(tz=self._scheduler.tz)
        for key, value in trigger.items():
            if key not in {"trigger_once", "year", "month", "day", "week", "day_of_week", "hour",
                           "minute", "second", "start_date", "end_date"}:
                issues[key] = "意外键名"
                continue

            elif key in {"trigger_once", "start_date", "end_date"}:
                try:
                    dt = datetime.fromisoformat(value)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=self._scheduler.tz)

                except ValueError:
                    issues[key] = f"<{value}> 不是ISO8601格式的字符串"
                    continue

                else:
                    if key == "trigger_once" and dt <= now:
                        issues[key] = f"指定的执行时间已过期，当前时间：{now.isoformat()}"
                        continue

            elif key == "year":
                if value.isdigit():
                    if len(value) != 4:
                        issues[key] = "year的值不是4位数字"
                        continue

                    if int(value) < now.year:
                        issues[key] = f"指定的执行时间已过期，当前时间：{now.isoformat()}"
                        continue

            elif key == "month":
                error = self._check_trigger(value, 1, 12)
                if error:
                    issues[key] = error
                    continue

            elif key == "day":
                error = self._check_trigger(value, 1, 31)
                if error:
                    issues[key] = error
                    continue

            elif key == "week":
                error = self._check_trigger(value, 1, 53)
                if error:
                    issues[key] = error
                    continue

            elif key == "day_of_week":
                temp_value = value.replace('*', '').replace(',', '-')
                values = temp_value.split('-')
                for t in values:  # type: str
                    t = t.strip()
                    if not t:
                        continue

                    if t.isdigit():
                        if int(t) < 0 or int(t) > 6:
                            issues[key] = "值超出范围。允许范围0-6"
                            continue

                    else:
                        if t not in {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}:
                            issues[key] = '星期缩写错误。允许值Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]'
                            continue

            elif key == "hour":
                error = self._check_trigger(value, 0, 23)
                if error:
                    issues[key] = error
                    continue

            elif key in {"minute", "second"}:
                error = self._check_trigger(value, 0, 59)
                if error:
                    issues[key] = error
                    continue

        if issues:
            error = "trigger格式有误：\n"
            for k, v in issues.items():
                error += f"[{k}]: {v}\n"

            return error

        if tool_name in self.functions_default_setting:
            callback = self.functions_default_setting[tool_name]["callback"]

        new_task = self.add_schedule_task(
            tool_name,
            trigger=trigger,
            params=arguments,
            name=task_name,
            callback=callback
        )
        if new_task is None:
            raise ToolNotExistError(f"Tool {tool_name} not exist")

        return new_task.id

    def cancel_schedule_task(
            self,
            task_id: str
    ) -> str:
        """
        取消一个定时任务
        :param task_id: 定时任务id
        :return: 成功: 成功提示
        """
        self._scheduler.remove_job(task_id)
        return f"定时任务[{task_id}]已取消"

    def list_tasks(self, list_all: bool = False, tail: int = 10) -> dict:
        """
        查询当前的定时、运行中和已完成任务。
        :param list_all: 为 True 时从所有已完成任务中取，否则仅从尚未通过此工具返回的已完成任务中取。
        :param tail: 每个分类按当前顺序取最后 N 条，默认 10，传 0 返回空列表。
        :return: 包含 schedule、running、accomplished 三个列表的字典。
        """
        if tail < 0:
            raise ValueError("tail 不能小于 0")

        if tail == 0:
            return {"schedule": [], "running": [], "accomplished": []}

        result = self.get_tasks_list()
        if not list_all:
            unread = self._task_queue.show_tasks
            result["accomplished"] = [
                task for task in result["accomplished"] if task["task_id"] in unread
            ]

        result = {category: tasks[-tail:] for category, tasks in result.items()}
        if not list_all:
            self._task_queue.show_tasks.difference_update(
                task["task_id"] for task in result["accomplished"]
            )

        return result

    async def get_task_info(self, task_id: str, wait: bool = False) -> dict:
        """
        获取指定ID的任务结果。
        :param task_id: 任务id。
        :param wait: 是否等待任务完成。若为True，则会等待任务运行完毕才返回结果。对于长耗时任务 **切勿** 等待。
        :return:成功: 一个嵌套字典：{"status": str, "result": Any, "exceptions": List[exception messages]};
        任务未完成，且wait为False: 则返回一个运行中字典{"result": "Task Running"};
        任务不存在: 返回一个不存在字典{"result": "Task Not Found"}
        """
        normal_task_lookup: dict[str, AgentTask] = self._get_task_lookup()
        if task_id in normal_task_lookup:
            task = normal_task_lookup[task_id]
            if task.status not in _ts_done:
                if not wait:
                    result = task.to_llm()
                    result["result"] = "Task Running"
                    return result

                else:
                    await task.event.wait()

            return task.to_llm()

        elif task_id in self._schedule_tasks.tasks:
            job = self._scheduler.check_job(task_id)
            task = self._schedule_tasks.tasks[task_id]
            if job is None:
                result = task.to_llm()
                result["exceptions"] = ["任务未安排或已丢失"]
                result["last_fire_at"] = None
                result["next_run_at"] = None
                return result

            task.next_run_at = f"{job.next_run_time:%y-%m-%d %H:%M:%S}" if job.next_run_time else None
            return task.to_llm()

        else:
            return {"result": "Task Not Found"}

    def list_external_tools(self) -> dict:
        """
        列出所有外部工具，根据需要使用 load_external_tool 获取请求格式，然后使用 run_external_tool 执行。
        :return:成功: 返回带详细说明的外部工具字典。若无外部工具则为空字典
        """
        remapping = {"external tools": {}}
        for k, v in self._functions_source_mapping.items():
            for s, c in v.items():
                if c not in self._functions:
                    continue

                function = self._functions[c]
                description = build_tool_payloads(function)["openai"]["function"]["description"]
                helper = {"source_name": s, "tool_name": k, "description": description}
                remapping["external tools"].setdefault(s, []).append(helper)

        return remapping if remapping["external tools"] else {}

    def load_external_tool(self, source_name: str,tool_name: str) -> dict | str:
        """
        返回指定外部工具的具体调用方法
        :param source_name: 外部工具源名称(MCP/SKILL名字)。
        :param tool_name: 外部工具的tool_name。
        :return: 成功: 返回外部工具请求体字典;
        source不存在: 返回"工具源 <source_name> 不存在";
        tool不存在: 返回"工具 <tool_name> 不存在"
        """
        if tool_name not in self._functions_source_mapping:
            return f"工具 {tool_name} 不存在"

        if source_name not in self._functions_source_mapping[tool_name]:
            return f"工具源 {source_name} 不存在"

        call_name = self._get_call_name(tool_name, source_name)
        if call_name not in self._functions:
            self._logger.error(f"工具 {source_name}: {call_name} 已丢失")
            return f"工具 {call_name} 不存在"

        function = self._functions[call_name]
        instruction = build_tool_payloads(function)["openai"]["function"]
        helper = {"source_name": source_name, "tool_name": tool_name, **instruction}
        return helper

    async def object_method_executor(
            self,
            object_id: str,
            method_name: str,
            arguments: dict,
            goal_id: str | None = None,
    ) -> _ObjectExecuteResult | str:
        """
        执行已托管对象的公开方法，返回的合法对象会转换为 object_id 字符串.
        :param object_id: 已托管对象的 ID.
        :param method_name: 对象方法名，可先查询对应方法的 schema.
        :param arguments: 按方法 schema 传入的参数字典，不需要 self 或 cls.
        :param goal_id: 可选，指定本次调用所属的 Goal。省略时使用对象的默认 Goal。
            默认 Goal 已结束或丢失时，方法按无 Goal 执行。显式指定的 Goal 只影响本次调用。
        :return: 工具配置 wait=True 时返回完整结果字典，否则返回子任务创建提示；结果由任务系统反馈.
        """
        manager = self._skills.OBJECT_TOOL
        explicit_goal = goal_id is not None
        lookup_tasks = self._get_task_lookup(True)
        self_id = self.get_self_id()
        if not self_id or self_id not in lookup_tasks:
            raise ValueError("父任务id不存在")

        parent_task = lookup_tasks[self_id]
        parent_task.retry_limit = 1
        response = _ObjectExecuteResult(
            object_id=object_id,
            object_class_name="",
            object_class_key="",
            source_skill_name="",
            source_tool_name="",
            exceptions=[],
            result=None,
            message="对象方法执行失败",
        )
        setting = {"wait": False, "callback": "CALL"}
        params = {}
        task_name = f"object:{object_id}.{method_name}"

        def finish(result: Any = None, *, error: str = "") -> _ObjectExecuteResult:
            # 同步方法可能在线程池中超时，迟到的结果不应再托管或续期。
            if inspect.iscoroutine(result):
                result.close()

            if sub_task.event.is_set():
                return response

            if not error:
                try:
                    if inspect.isawaitable(result):
                        raise ObjectToolReturnTypeError("对象方法返回了未等待的 awaitable")

                    response["result"] = manager._convert_result(
                        result, response["source_skill_name"], method_name, contract,
                    )
                    current_proxy = manager._hook_objects.get(object_id)
                    if current_proxy is not None:
                        current_proxy.renew()

                    response["message"] = "对象方法执行成功"
                    if type(result) in contract.allowed_runtime_classes:
                        response["message"] += f"，已将结果对象转换为 object_id {response['result']}"

                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"

            if error and not sub_task.event.is_set():
                response["exceptions"] = [error]
                sub_task.results["result"] = response
                result = None
                raise ObjectToolError(error)

            return response

        def bind_method() -> Callable:
            # 任务只保留对象 ID 和类上的描述器，执行时才绑定实例。
            if sub_task.event.is_set():
                raise ObjectToolError("对象方法任务已结束")

            current_proxy = manager._get_object_proxy(object_id)
            instance = current_proxy._hook_object
            if current_proxy.expired() or instance is None or type(instance) is not obj_class:
                raise ObjectToolProxyNotFoundError(object_id)

            return raw.__get__(instance, obj_class)

        try:
            proxy = manager._get_object_proxy(object_id)
            response["source_skill_name"] = proxy.source_skill_name
            response["source_tool_name"] = proxy.source_method_name
            obj = proxy.object
            if obj is None:
                raise ObjectToolProxyNotFoundError(object_id)

            if not explicit_goal:
                goal_id = proxy.default_goal_id

            obj_class = type(obj)
            response["object_class_name"] = obj_class.__name__
            task_name = f"object:{proxy.source_skill_name}.{obj_class.__qualname__}.{method_name}"
            classes = manager._method_catalogs.get(proxy.source_skill_name, {})
            directory = classes.get(obj_class)
            if method_name.startswith('_') or directory is None or method_name not in directory.methods:
                raise ObjectToolAttributeError(f"对象 [{object_id}] 没有可用方法 [{method_name}]")

            setting = {**setting, **directory.settings.get(method_name, {})}
            raw = inspect.getattr_static(directory.hook_class, method_name, None)
            func = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
            if func is not directory.methods[method_name]:
                raise ObjectToolAttributeError(f"对象 [{object_id}] 方法 [{method_name}] 已变更")

            method = raw.__get__(obj, obj_class)
            if inspect.isgeneratorfunction(method) or inspect.isasyncgenfunction(method):
                raise ObjectToolRegistrationError("对象工具不支持生成器或异步生成器函数")

            check = validate_tool_arguments(method, arguments)
            if not check.ok:
                raise ToolArgumentsError("; ".join(f"{issue.path}: {issue.message}" for issue in check.issues))

            params = check.normalized_args
            return_classes = set(directory.sub_object_methods.get(method_name, ()))
            if return_classes:
                contract = manager._build_return_contract(method, return_classes, set(classes))

            else:
                annotation = get_type_hints(method, include_extras=True).get("return", inspect.Signature.empty)
                contract = ObjectReturnContract(annotation, annotation, frozenset(), frozenset())

        except Exception as exc:
            params = {}
            wrapped = partial(finish, error=f"{type(exc).__name__}: {exc}")

        else:
            response["object_class_key"] = object_class_key(obj_class)
            if inspect.iscoroutinefunction(method):
                async def wrapped(**kwargs) -> _ObjectExecuteResult:
                    try:
                        result = await bind_method()(**kwargs)
                        if inspect.isawaitable(result):
                            result = await result

                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    else:
                        return finish(result)

                    return finish(error=error)

            else:
                def wrapped(**kwargs) -> _ObjectExecuteResult:
                    try:
                        result = bind_method()(**kwargs)

                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    else:
                        return finish(result)

                    return finish(error=error)

        sub_task = AgentTask(
            function={task_name: wrapped},
            name=task_name,
            input_params=params,
            call_id=parent_task.call_id,
            data={
                "object_id": object_id,
                "method_name": method_name,
                "arguments": arguments,
                "source_skill_name": response["source_skill_name"],
                "object_class_key": response["object_class_key"],
            },
            retry_limit=1,
            callback=CallbackMode(setting["callback"]),
            is_wait=setting["wait"],
        )
        await self._enqueue_task(
            sub_task,
            goal_id=goal_id,
            persist_pending=False,
            allow_unbound=not explicit_goal,
        )

        # 与 run_external_tool 一样，将原 tool call 的结果关联到实际执行的子任务。
        call_id = parent_task.call_id
        if call_id not in self._last_call_ids:
            await asyncio.sleep(1)

        if call_id in self._last_call_ids:
            self._last_call_ids[call_id] = sub_task.id

        if sub_task.is_wait:
            await sub_task.event.wait()
            if "result" not in sub_task.results:
                response["exceptions"] = [f"对象方法任务{translate_task_status(sub_task.status)}"]

            return sub_task.results.get("result", response)

        return f"已创建对象方法任务[{sub_task.id}]"

    async def run_external_tool(
            self,
            source_name: str,
            tool_name: str,
            arguments: dict = None,
            callback: Literal["ALWAYS", "EXCEPTION", "NEVER"] = "NEVER",
            goal_id: str | None = None,
    ) -> Any | str:
        """
        外部工具执行器，返回调用的外部工具的结果。
        调用任何外部工具前，必须确保已通过 load_external_tool 获取具体的请求格式
        :param source_name: 外部工具源名称(MCP/SKILL名字)。
        :param tool_name: 外部工具的tool_name。
        :param arguments: 输入参数。
        :param callback: 任务完成时是否执行一次LLM请求。 ALWAYS: 无论任务成功还是失败都请求;
        EXCEPTION: 仅在失败或异常时请求; NEVER: 任何情况都不请求。
        :param goal_id: 可选，实际执行任务所属的 Goal。
        :return: 成功: 返回外部工具的结果/异常;
        tool不存在: 抛出"工具 <tool_name> 不存在"异常;
        source不存在: 抛出"工具源 <source_name> 异常"
        """
        parent_task = self._get_task_lookup(True).get(self.get_self_id())
        if parent_task is not None:
            parent_task.retry_limit = 1  # 实际工具由子任务负责重试，父任务只派发一次。

        if arguments is None:
            arguments = {}

        if tool_name in self._functions_source_mapping:
            if source_name not in self._functions_source_mapping[tool_name]:
                raise ToolNotExistError(f"工具源 {source_name} 不存在")

            call_name = self._get_call_name(tool_name, source_name)
            if call_name not in self._functions:
                raise ToolNotExistError(f"工具 {call_name} 不存在")

        elif tool_name in self._functions:
            call_name = tool_name

        else:
            raise ToolNotExistError(f"工具 {tool_name} 不存在")

        if source_name in self._skills.skills:
            self._skills.skills[source_name].last_use = time.time()

        function = self._functions[call_name]
        check = validate_tool_arguments(function, arguments)
        if not check.ok:
            raise ToolArgumentsError(f"调用外部工具[{tool_name}]传入参数有误: \n{[e.to_dict() for e in check.issues]}")

        wait = self._skills.tools_default_setting.get(source_name, {}).get(tool_name, {}).get("wait", False)
        default_callback = self._skills.tools_default_setting.get(source_name, {}).get(tool_name, {}).get("callback", "")
        callback = default_callback or callback

        # 创建子任务
        if parent_task is None:
            raise ValueError("父任务id不存在")

        name = self._functions_name_mapping.get(call_name, "")
        call_id = parent_task.call_id
        sub_task = await self.add_task(
            call_name,
            arguments,
            name=name,
            call_id=call_id,
            callback=callback,  # type: ignore
            wait=wait,
            goal_id=goal_id,
        )

        # 修改call_id
        if call_id not in self._last_call_ids:
            await asyncio.sleep(1)  # 可能还没加入

        if call_id in self._last_call_ids:
            self._last_call_ids[call_id] = sub_task.id

        if sub_task.is_wait:
            await sub_task.event.wait()
            parent_task.exceptions.extend(sub_task.exceptions)
            if sub_task.status is not TaskStatus.DONE:
                raise SubTaskError(f"子任务[{sub_task.id}]{translate_task_status(sub_task.status)}")

            return sub_task.results["result"]

        else:
            return f"已创建外部工具任务[{sub_task.id}]"

    def memorandum(self, note: str, callback: Literal["ALWAYS", "EXCEPTION", "NEVER"] = "ALWAYS") -> str:
        """
        搭配定时任务使用，输入一个字符串，返回该字符串，用作记事本。
        :param note: 字符串，用LLM能理解的方式记录。
        :param callback: 任务完成时是否执行一次LLM请求。 ALWAYS: 无论任务成功还是失败都请求;
        EXCEPTION: 仅在失败或异常时请求; NEVER: 任何情况都不请求。
        :return: 成功: 输入的字符串
        """
        task_id = self.get_self_id()
        if task_id in self._schedule_tasks.tasks:
            self._schedule_tasks.tasks[task_id].callback = callback

        return note
