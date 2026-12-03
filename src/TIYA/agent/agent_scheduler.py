from __future__ import annotations
__version__ = "0.1.0"

import asyncio
import json
from io import StringIO
from typing import Callable, TYPE_CHECKING
from datetime import datetime
from threading import RLock
from tzlocal import get_localzone
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.job import Job
from apscheduler.jobstores.base import JobLookupError
from zoneinfo import ZoneInfo

from TIYA.executor import AGENT_EXECUTOR
from TIYA.logger import get_logger
from .agent_store import AgentStore, ScheduledTaskRecord

if TYPE_CHECKING:
    from .agent_structure import AgentScheTask, Trigger, AgentScheTaskManage
    from .agent import BaseAgent


_log = get_logger()
_AGENTS: dict[str, BaseAgent] = {}

async def run_task(task_id: str, agent_id: str):
    if agent_id not in _AGENTS:
        _log.warning(f"定时任务宿主 Agent 已丢失，id: {agent_id}")
        return

    try:
        agent = _AGENTS[agent_id]
        await agent._scheduler.run_job(agent.run_schedule_task, task_id)

    except ReferenceError:
        _AGENTS.pop(agent_id, None)

class ScheduleTaskExistError(Exception):
    """已存在相同的定时任务"""
    pass


class AsyncSchedulerManager:
    """
    异步定时任务管理器
    采用APScheduler(v3.11)
    """
    def __init__(
            self,
            agent_id: str,
            tasks_manager: AgentScheTaskManage,
            store: AgentStore,
            timezone: str | None = None,
    ):
        try:
            if timezone is None:
                timezone = get_localzone()

            else:
                timezone = ZoneInfo(timezone)

        except:
            timezone = ZoneInfo("Asia/Shanghai")

        self.tz = timezone
        self.store = store
        self.agent_id = agent_id
        self.scheduler = AsyncIOScheduler(timezone=timezone)
        self.tasks_manager = tasks_manager
        self._job_lock = RLock()
        self._running_jobs: set[asyncio.Task] = set()

    async def start(self, functions: dict[str, Callable]) -> None:
        loop = asyncio.get_running_loop()
        records = await loop.run_in_executor(AGENT_EXECUTOR, self.store.load_schedules)
        self.tasks_manager.from_dict(
            {task_id: record["task"] for task_id, record in records.items()}, functions
        )
        jobs = [
            records[task_id]["job"]
            for task_id in self.tasks_manager.tasks
        ]
        self.scheduler.start(paused=True)
        try:
            self.scheduler.import_jobs(StringIO(json.dumps({"version": 1, "jobs": jobs})))
            for job in self.scheduler.get_jobs():
                job._scheduler = self.scheduler
                job._jobstore_alias = "default"
                job.modify(args=[job.id, self.agent_id])

        except Exception:
            self.scheduler.shutdown(wait=False)
            raise

        self.scheduler.resume()

    async def run_job(self, function: Callable, task_id: str) -> None:
        running = asyncio.current_task()
        if running is None:
            return

        self._running_jobs.add(running)
        try:
            await function(task_id)
        finally:
            self._running_jobs.discard(running)

    async def shutdown(self, *, save=True) -> None:
        if not self.scheduler.running:
            return

        self.scheduler.pause()
        loop = asyncio.get_running_loop()
        try:
            if save:
                await loop.run_in_executor(AGENT_EXECUTOR, self.save_task)

        finally:
            jobs = tuple(self._running_jobs)
            for job in jobs:
                job.cancel()

            self.scheduler.shutdown(wait=False)
            await asyncio.gather(*jobs, return_exceptions=True)

    def save_task(self) -> None:
        """成对保存定时任务定义和运行状态，包括暂停的任务。"""
        with self._job_lock:
            if not self.scheduler.running:
                return

            exported = StringIO()
            self.scheduler.export_jobs(exported)
            records: dict[str, ScheduledTaskRecord] = {}
            for job in json.loads(exported.getvalue())["jobs"]:
                task = self.tasks_manager.tasks.get(job["id"])
                if task is None:
                    continue

                definition = task.to_dict()
                definition["paused"] = job["next_run_time"] is None
                records[job["id"]] = {"task": definition, "job": job}

            self.store.save_schedules(records)

    def _normalize_dt(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=self.tz)

        return dt.astimezone(self.tz)

    def _parse_trigger(self, data: Trigger) -> BaseTrigger:
        if data.trigger_once:
            dt = datetime.fromisoformat(data.trigger_once)
            return DateTrigger(self._normalize_dt(dt))

        else:
            data = data.to_dict()
            data.pop("trigger_once", None)
            if "start_date" in data:
                data["start_date"] = self._normalize_dt(datetime.fromisoformat(data["start_date"]))

            if "end_date" in data:
                data["end_date"] = self._normalize_dt(datetime.fromisoformat(data["end_date"]))

            return CronTrigger(**data, timezone=self.tz)

    def fire_job_immediately(self, task: str | AgentScheTask):
        if not isinstance(task, str):
            task = task.id

        self.scheduler.modify_job(task, next_run_time=datetime.now(tz=self.tz))

    # ==========
    # 增删改查
    # ==========

    # 增
    def add_job(self, task: AgentScheTask) -> Job:
        trigger = self._parse_trigger(task.trigger_spec)
        with self._job_lock:
            if self.tasks_manager.is_exist(task):
                raise ScheduleTaskExistError(f"id: [{task.id}], name: [{task.name}]")

            self.tasks_manager.tasks[task.id] = task
            try:
                job = self.scheduler.add_job(
                    func=run_task,
                    trigger=trigger,
                    id=task.id,
                    name=task.name if task.name else None,
                    args=[task.id, self.agent_id],
                    misfire_grace_time=30,
                    coalesce=True,
                    max_instances=1,
                    replace_existing=True
                )

            except Exception:
                self.tasks_manager.remove(task)
                raise

            task.next_run_at = str(job.next_run_time)
            self.save_task()
            return job

    # 删
    def remove_job(self, task: AgentScheTask | str):
        with self._job_lock:
            job = self.check_job(task)
            if job is not None:
                self.scheduler.remove_job(job.id)

            self.tasks_manager.remove(task)
            self.save_task()

    def discard_orphan_job(self, job_id: str) -> None:
        """状态刷新只清理内存 job，后台保存会同步过滤缺失定义的记录。"""
        if job_id in self.tasks_manager.tasks:
            return

        try:
            self.scheduler.remove_job(job_id)

        except JobLookupError:
            pass

    # 改
    def edit_job(self, task: AgentScheTask):
        with self._job_lock:
            job = self.scheduler.get_job(task.id)
            if job is None:
                return

            self.scheduler.modify_job(
                task.id, trigger=self._parse_trigger(task.trigger_spec), name=task.name
            )
            self.save_task()

    # 查
    def list_job(self) -> list[Job]:
        return self.scheduler.get_jobs()

    # 查
    def check_job(self, task: AgentScheTask | str) -> Job | None:
        if not isinstance(task, str):
            task = task.id

        return self.scheduler.get_job(task)

    def pause_job(self, task: AgentScheTask | str):
        with self._job_lock:
            job = self.check_job(task)
            if job is None:
                return

            self.scheduler.pause_job(job.id)
            self.save_task()

    def resume_job(self, task: AgentScheTask | str):
        with self._job_lock:
            job = self.check_job(task)
            if job is None:
                return

            self.scheduler.resume_job(job.id)
            self.save_task()
