from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from TIYA.LLM_connect import Prompts, TextPrompt


@dataclass(slots=True)
class _RunRequest:
    prompts: Prompts | TextPrompt
    from_user: bool
    merge: bool
    result: asyncio.Future[Prompts | None]
    context: contextvars.Context


class AgentRunQueue:
    """Serialize control requests and batch adjacent requests that opt in."""

    def __init__(
            self,
            execute: Callable[[Prompts | TextPrompt, bool, bool], Awaitable[Prompts | None]],
            is_suspended: Callable[[], bool],
    ):
        self._execute = execute
        self._is_suspended = is_suspended
        self._pending: list[_RunRequest] = []
        self._active: list[_RunRequest] = []
        self._dispatcher: asyncio.Task[None] | None = None
        self._running: asyncio.Task[Prompts | None] | None = None
        self._closed = False

    def submit(
            self,
            prompts: Prompts | TextPrompt,
            from_user: bool,
            merge: bool,
    ) -> asyncio.Future[Prompts | None]:
        result = asyncio.get_running_loop().create_future()
        if self._closed:
            result.set_result(None)
            return result

        request = _RunRequest(prompts, from_user, merge, result, contextvars.copy_context())
        self._pending.append(request)
        result.add_done_callback(self._cancel_abandoned_batch)
        if self._dispatcher is None:
            self._dispatcher = asyncio.create_task(self._dispatch())

        return result

    def _cancel_abandoned_batch(self, result: asyncio.Future[Prompts | None]) -> None:
        if result.cancelled() and self._running is not None:
            if all(request.result.cancelled() for request in self._active):
                self._running.cancel()

    def _next_batch(self) -> list[_RunRequest]:
        self._pending = [request for request in self._pending if not request.result.cancelled()]
        suspended = self._is_suspended()
        for index, request in enumerate(self._pending):
            if request.from_user or not suspended:
                break

        else:
            return []

        end = index + 1
        if request.merge:
            for next_request in self._pending[end:]:
                if not next_request.merge or next_request.from_user != request.from_user:
                    break

                end += 1

        batch = self._pending[index:end]
        del self._pending[index:end]
        return batch

    async def _dispatch(self) -> None:
        try:
            while not self._closed and (batch := self._next_batch()):
                first = batch[0]
                try:
                    prompts = first.prompts
                    if len(batch) > 1:
                        prompts = Prompts(TextPrompt(
                            role="user",
                            text="以下为合并消息请求序列，若有冲突以新消息为准"
                        ))
                        for index, request in enumerate(batch, start=1):
                            prompts.append(TextPrompt("user", f"[消息 {index}]"))
                            prompts.append(request.prompts)

                    self._active = batch
                    # noinspection PyTypeChecker
                    self._running = asyncio.create_task(
                        self._execute(prompts, first.from_user, len(batch) > 1), context=first.context,
                    )
                    response = await self._running
                except asyncio.CancelledError:
                    response = None
                except Exception as exc:
                    for request in batch:
                        if not request.result.done():
                            request.result.set_exception(exc)

                    continue
                finally:
                    self._running = None
                    self._active = []

                for request in batch:
                    if not request.result.done():
                        request.result.set_result(response)

        finally:
            self._dispatcher = None

    async def close(self) -> None:
        self._closed = True
        for request in self._pending:
            if not request.result.done():
                request.result.set_result(None)

        self._pending.clear()
        if self._running is not None:
            self._running.cancel()

        if self._dispatcher is not None:
            await self._dispatcher

