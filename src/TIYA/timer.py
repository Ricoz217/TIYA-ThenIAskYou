from __future__ import annotations
"""
timer.py
死循环的异步计时器
"""
import inspect
import asyncio
from enum import Enum, auto
from typing import Callable

from TIYA.logger import get_logger

_log = get_logger()

class TimeInterval(Enum):
    FIVE_SECOND = auto()
    FIFTEEN_SECOND = auto()
    ONE_MINUTE = auto()
    FIVE_MINUTE = auto()
    FIFTEEN_MINUTE = auto()
    THIRTY_MINUTE = auto()
    ONE_HOUR = auto()
    THREE_HOUR = auto()
    SIX_HOUR = auto()
    ONE_DAY = auto()


class _Timer:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._loop: asyncio.Task | None = None
        self._stopped = True
        self._add_cache: dict[Callable, TimeInterval] = {}
        self._remove_cache: set[Callable] = set()
        self._five_second: set[Callable] = set()
        self._fifteen_second: set[Callable] = set()
        self._one_minute: set[Callable] = set()
        self._five_minute: set[Callable] = set()
        self._fifteen_minute: set[Callable] = set()
        self._thirty_minute: set[Callable] = set()
        self._one_hour: set[Callable] = set()
        self._three_hour: set[Callable] = set()
        self._six_hour: set[Callable] = set()
        self._one_day: set[Callable] = set()
        self._interval_mapping = {
            TimeInterval.FIVE_SECOND: self._five_second,
            TimeInterval.FIFTEEN_SECOND: self._fifteen_second,
            TimeInterval.ONE_MINUTE: self._one_minute,
            TimeInterval.FIVE_MINUTE: self._five_minute,
            TimeInterval.FIFTEEN_MINUTE: self._fifteen_minute,
            TimeInterval.THIRTY_MINUTE: self._thirty_minute,
            TimeInterval.ONE_HOUR: self._one_hour,
            TimeInterval.THREE_HOUR: self._three_hour,
            TimeInterval.SIX_HOUR: self._six_hour,
            TimeInterval.ONE_DAY: self._one_day
        }
        self._callable_mapping: dict[Callable, TimeInterval] = {}

        self.register_sync(self._drain_cache, TimeInterval.ONE_MINUTE)

    async def _trigger(self, sleep: float, container: set[Callable]):
        while True:
            await asyncio.sleep(sleep)
            async with self._lock:
                for c in container:
                    if self._stopped:
                        return

                    try:
                        if inspect.iscoroutinefunction(c):
                            await c()

                        else:
                            c()

                        await asyncio.sleep(0)

                    except Exception as exc:
                        _log.error("全局定时器触发错误: ", exc=exc)

    async def _run(self):
        try:
            tasks = [
                self._trigger(5, self._five_second),
                self._trigger(15, self._fifteen_second),
                self._trigger(60, self._one_minute),
                self._trigger(300, self._five_minute),
                self._trigger(900, self._fifteen_minute),
                self._trigger(1800, self._thirty_minute),
                self._trigger(3600, self._one_hour),
                self._trigger(10800, self._three_hour),
                self._trigger(21600, self._six_hour),
                self._trigger(86400, self._one_day)
            ]
            tasks = [asyncio.create_task(coro) for coro in tasks]
            await asyncio.gather(*tasks)

        except asyncio.CancelledError:
            return

    async def _drain_cache(self):
        async with self._lock:
            mirror = self._add_cache.copy()
            self._add_cache.clear()
            for func, interval in mirror.items():
                if func in self._callable_mapping:
                    self._interval_mapping[self._callable_mapping[func]].remove(func)

                self._callable_mapping[func] = interval
                self._interval_mapping[interval].add(func)

            mirror = self._remove_cache.copy()
            self._remove_cache.clear()
            for func in mirror:
                if func not in self._callable_mapping:
                    continue

                interval = self._callable_mapping[func]
                self._callable_mapping.pop(func)
                self._interval_mapping[interval].remove(func)

    async def register(self, func: Callable, interval: TimeInterval):
        """注册到指定计时器，必须是轻量，无参数的函数对象，否则会堵塞。建议使用异步函数"""
        if not callable(func):
            raise TypeError("func 必须是 Callable")

        if interval not in self._interval_mapping:
            raise TypeError("interval 必须是 TimeInterval 对象")

        async with self._lock:
            if func in self._callable_mapping:
                self._interval_mapping[self._callable_mapping[func]].remove(func)

            self._callable_mapping[func] = interval
            self._interval_mapping[interval].add(func)

    def register_sync(self, func: Callable, interval: TimeInterval):
        """同步注册方法"""
        if not callable(func):
            raise TypeError("func 必须是 Callable")

        if interval not in self._interval_mapping:
            raise TypeError("interval 必须是 TimeInterval 对象")

        self._add_cache[func] = interval

    async def remove(self, func: Callable):
        async with self._lock:
            if func not in self._callable_mapping:
                return

            interval = self._callable_mapping[func]
            self._callable_mapping.pop(func)
            self._interval_mapping[interval].remove(func)

    def remove_sync(self, func: Callable):
        """同步的移除方法"""
        self._remove_cache.add(func)

    async def start(self):
        """如果有已经存在的计时器，会重新计时"""
        self._stopped = False
        if self._loop is not None:
            self._loop.cancel()

        self._loop = asyncio.create_task(self._run())

    def stop(self):
        self._stopped = True
        if self._loop is not None:
            self._loop.cancel()

TIMER = _Timer()

__all__ = ["TIMER", "TimeInterval"]