from __future__ import annotations

import asyncio
import codecs
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Awaitable, Callable, Literal, Protocol, TypedDict
from uuid import uuid4


ShellMode = Literal["manual", "on_output", "interval"]
ShellBackend = Literal["host", "docker"]
ShellType = Literal["powershell", "bash"]


class EventSink(Protocol):
    def __call__(
            self,
            *,
            skill_name: str,
            tool_name: str,
            content: object,
            coalesce_key: str | None = None,
    ) -> bool: ...


class OutputLine(TypedDict):
    line: int
    stream: Literal["stdout", "stderr"]
    text: str
    partial: bool


class ShellOutput(TypedDict):
    reference_id: str
    lines: list[OutputLine]
    next_cursor: int
    first_available_line: int | None
    last_available_line: int | None
    gap: bool
    truncated: bool
    running: bool
    returncode: int | None


class ShellWriteResult(TypedDict):
    reference_id: str
    bytes_written: int


class ShellCloseResult(TypedDict):
    reference_id: str
    returncode: int | None


_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_WINDOWS_POWERSHELL_LAUNCHER = """\
import ctypes
import os
import subprocess
import sys

# Wait until TIYA has assigned this launcher to the shell's job object.
if os.read(0, 1) != b"\\n":
    sys.exit(1)

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
if not kernel32.SetConsoleCP(65001) or not kernel32.SetConsoleOutputCP(65001):
    raise ctypes.WinError(ctypes.get_last_error())

sys.exit(subprocess.call(sys.argv[1:]))
"""
_DOCKER_IMAGE = "bash:5.2"
_DOCKER_READY = "TIYA_SANDBOX_READY"
_DOCKER_LEASE_SECONDS = 120
_DOCKER_LEASE_SCRIPT = r'''
printf '%s\n' "$1"
while IFS= read -r -t "$2" renewal && [[ "$renewal" == renew ]]; do :; done
'''
_DOCKER_SHELL_SCRIPT = r'''
set -m
bash --noprofile --norc -c 'printf "%s\n" "$$" > "$1" || exit; exec bash --noprofile --norc' tiya-shell "$1" <&0 &
pid=$!
wait "$pid"
status=$?
kill -KILL -- "-$pid" 2>/dev/null || true
rm -f -- "$1"
exit "$status"
'''
_DOCKER_STOP_SHELL_SCRIPT = r'''
if [[ -f "$1" ]] && IFS= read -r pid < "$1" && [[ "$pid" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || true
fi
rm -f -- "$1"
'''


def _docker_shell_user() -> str:
    if os.name == "posix" and os.getuid() != 0:
        return f"{os.getuid()}:{os.getgid()}"

    return "1000:1000"


def docker_argv(name: str, workspace: Path, image: str) -> list[str]:
    """启动由后端通过 stdin 续租的容器，工作区持久化到 Agent 的 TEMP。"""
    mount = str(workspace)
    if "," in mount:
        raise ValueError("Docker 工作区路径不能包含逗号")

    # 租约进程使用不同的非 root 用户，避免 Shell 向它发信号或访问它的 stdin。
    watchdog_user = "65533:65533" if _docker_shell_user().startswith("65534:") else "65534:65534"

    return [
        "docker", "run", "--rm", "--interactive", "--init", "--name", name,
        "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
        "--pids-limit", "128", "--memory", "512m", "--cpus", "2", "--user", watchdog_user,
        "--env", "HOME=/tmp", "--mount", f"type=bind,source={mount},target=/workspace",
        "--workdir", "/", "--entrypoint", "bash", image, "--noprofile", "--norc",
        "-c", _DOCKER_LEASE_SCRIPT, "tiya-sandbox", _DOCKER_READY, str(_DOCKER_LEASE_SECONDS),
    ]


async def _docker_cleanup(*args: str) -> None:
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=10)
    except (TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            process.kill()

        await process.wait()
        raise

    if process.returncode and b"no such container" not in stderr.lower() and b"is not running" not in stderr.lower():
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Docker 清理失败: {detail or process.returncode}")


class _DockerSandbox:
    """一个 Agent 的容器及其租约。Shell 通过各自的 docker exec 进程连接。"""

    _RENEW_INTERVAL = 30

    def __init__(self, name: str, process: asyncio.subprocess.Process):
        self.name = name
        self._process = process
        self._lease_task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._process.returncode is None and self._lease_task is not None and not self._lease_task.done()

    @classmethod
    async def start(cls, workspace: Path) -> _DockerSandbox:
        if not shutil.which("docker"):
            raise RuntimeError("Docker 终端已启用，但找不到 Docker CLI")

        name = f"tiya-sandbox-{uuid4().hex}"
        process = await asyncio.create_subprocess_exec(
            *docker_argv(name, workspace, _DOCKER_IMAGE),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        sandbox = cls(name, process)
        assert process.stdout is not None
        detail = ""
        try:
            async with asyncio.timeout(60):
                while line := await process.stdout.readline():
                    if line.strip() == _DOCKER_READY.encode():
                        sandbox._lease_task = asyncio.create_task(sandbox._renew_lease())
                        return sandbox

                    detail = line.decode("utf-8", errors="replace").strip() or detail

            raise RuntimeError(f"Docker 容器启动失败。{detail or '容器提前退出'}")

        except (Exception, asyncio.CancelledError) as exc:
            try:
                await sandbox.close()
            except Exception as cleanup_error:
                exc.add_note(str(cleanup_error))

            raise

    async def _renew_lease(self) -> None:
        pipe = self._process.stdin
        assert pipe is not None
        try:
            while self._process.returncode is None:
                pipe.write(b"renew\n")
                await asyncio.wait_for(pipe.drain(), timeout=self._RENEW_INTERVAL)
                await asyncio.sleep(self._RENEW_INTERVAL)

        except OSError:
            pass
        finally:
            pipe.close()

    async def stop_shell(self, pidfile: str) -> None:
        await _docker_cleanup(
            "exec", "--user", _docker_shell_user(), self.name, "bash", "--noprofile", "--norc", "-c", _DOCKER_STOP_SHELL_SCRIPT,
            "tiya-shell", pidfile,
        )

    async def close(self) -> None:
        if self._lease_task is not None:
            self._lease_task.cancel()
            await asyncio.gather(self._lease_task, return_exceptions=True)

        if self._process.stdin is not None:
            self._process.stdin.close()

        try:
            await _docker_cleanup("rm", "-f", self.name)
        finally:
            if self._process.returncode is None:
                try:
                    self._process.kill()
                except ProcessLookupError:
                    pass

            await self._process.wait()


# noinspection PyTypeChecker
def _windows_job(pid: int):
    import win32api
    import win32con
    import win32job

    job = win32job.CreateJobObject(None, f"TIYA-Shell-{uuid4().hex}")
    try:
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
        try:
            win32job.AssignProcessToJobObject(job, handle)
        finally:
            handle.Close()

    except BaseException:
        job.Close()
        raise

    return job


class ShellSession:
    """一个持久 Shell 及其有界输出。所有会话操作在创建它的 Agent 事件循环上运行。"""

    _BUFFER_BYTES = 128 * 1024
    _BUFFER_LINES = 1000
    _RESPONSE_BYTES = 12 * 1024
    _LINE_CHARS = 1024

    def __init__(
            self,
            process: asyncio.subprocess.Process,
            container: _DockerSandbox | None,
            pidfile: str | None,
            mode: ShellMode,
            interval: float,
            notify_tail_lines: int,
            idle_seconds: float,
            enqueue: EventSink | None,
            released: Callable[[ShellSession], Awaitable[None]],
            allowed: Callable[[], bool],
            *,
            shell_type: ShellType,
    ):
        self._process = process
        self._shell_type = shell_type
        self._container = container
        self._pidfile = pidfile
        self._mode = mode
        self._interval = interval
        self._notify_tail_lines = notify_tail_lines
        self._idle_seconds = idle_seconds
        self._enqueue = enqueue
        self.reference_id = uuid4().hex
        self._coalesce_key = f"basic_ops:open_shell:{self.reference_id}"
        self._released = released
        self._allowed = allowed
        self._lines: deque[tuple[OutputLine, int]] = deque()
        self._size = 0
        self._next_line = 1
        self._readers_finished = 0
        self._last_used = asyncio.get_running_loop().time()
        self._changed = asyncio.Event()
        self._ready = asyncio.Event()
        self._marker = f"TIYA_SHELL_READY_{uuid4().hex}"
        self._stdin_lock = asyncio.Lock()
        self._close_task: asyncio.Task | None = None
        self._job = None
        self._background: list[asyncio.Task] = []

    @classmethod
    async def _start(
            cls,
            workspace: Path,
            cwd: Path,
            backend: ShellBackend,
            mode: ShellMode,
            interval: float,
            notify_tail_lines: int,
            idle_seconds: float,
            enqueue: EventSink | None,
            released: Callable[[ShellSession], Awaitable[None]],
            *,
            ttl_seconds: float,
            allowed: Callable[[], bool] = lambda: True,
            container: _DockerSandbox | None = None,
    ) -> ShellSession:
        pidfile = None
        powershell = backend == "host" and os.name == "nt"
        if backend == "docker":
            assert container is not None
            pidfile = f"/tmp/tiya-shell-{uuid4().hex}.pid"
            relative = cwd.relative_to(workspace).as_posix()
            workdir = "/workspace" if relative == "." else f"/workspace/{relative}"
            argv = [
                "docker", "exec", "--interactive", "--user", _docker_shell_user(), "--workdir", workdir, container.name,
                "bash", "--noprofile", "--norc", "-c", _DOCKER_SHELL_SCRIPT, "tiya-shell", pidfile,
            ]

        elif powershell:
            executable = shutil.which("pwsh") or shutil.which("powershell")
            if not executable:
                raise RuntimeError("找不到 PowerShell")

            # 直接启动解释器，避免 Windows 虚拟环境的重定向进程先派生子进程。
            argv = [
                sys._base_executable, "-I", "-S", "-c", _WINDOWS_POWERSHELL_LAUNCHER,
                executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "-",
            ]

        else:
            argv = ["bash", "--noprofile", "--norc"]

        if powershell:
            # 代码页由控制台共享，单独分配控制台才能只影响这个 Shell。
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
            process_options = {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": startupinfo}

        else:
            process_options = {"start_new_session": True} if os.name == "posix" else {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
            }

        process = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, **process_options,
        )
        session = cls(process, container, pidfile, mode, interval, notify_tail_lines, idle_seconds,
                      enqueue, released, allowed, shell_type="powershell" if powershell else "bash")
        assert process.stdout is not None and process.stderr is not None and process.stdin is not None
        session._background = [
            asyncio.create_task(session._drain(process.stdout, "stdout")),
            asyncio.create_task(session._drain(process.stderr, "stderr")),
        ]
        if powershell:
            ready = (
                "\n"  # 首字节唤醒启动器，后面的命令由 PowerShell 读取。
                f"Write-Output '{session._marker}'\n"
            )

        else:
            ready = f"printf '%s\\n' '{session._marker}'\n"

        try:
            if powershell:
                session._job = _windows_job(process.pid)

            process.stdin.write(ready.encode("utf-8"))
            await process.stdin.drain()
            await asyncio.wait_for(session._ready.wait(), timeout=60 if container else 10)
            if process.returncode is not None or session._readers_finished == 2:
                raise RuntimeError("终端进程提前结束")

        except (Exception, asyncio.CancelledError) as exc:
            await session.close()
            if isinstance(exc, asyncio.CancelledError):
                raise

            detail = "\n".join(line["text"] for line, _ in list(session._lines)[-8:])
            raise RuntimeError(f"终端启动失败。{detail or str(exc)}") from exc

        expires_at = asyncio.get_running_loop().time() + ttl_seconds
        session._background.append(asyncio.create_task(session._watch_lifetime(expires_at)))
        if mode != "manual" and enqueue is not None:
            session._background.append(asyncio.create_task(session._publish_output()))

        return session

    async def _drain(self, stream: asyncio.StreamReader, channel: Literal["stdout", "stderr"]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(stream.read(4096), 0.1) if pending else await stream.read(4096)
                except TimeoutError:
                    self._append(channel, pending, partial=True)
                    pending = ""
                    continue

                if not chunk:
                    pending += decoder.decode(b"", final=True)
                    if pending:
                        self._append(channel, pending, partial=True)

                    break

                pending += decoder.decode(chunk)
                lines = pending.split("\n")
                pending = lines.pop()
                for line in lines:
                    self._append(channel, line, partial=False)

                if len(pending) >= self._LINE_CHARS:
                    self._append(channel, pending, partial=True)
                    pending = ""

        finally:
            self._readers_finished += 1
            if self._readers_finished == 2:
                self._ready.set()
                self._changed.set()

    def _append(self, channel: Literal["stdout", "stderr"], text: str, *, partial: bool) -> None:
        text = _ANSI.sub("", text).rstrip("\r")
        if text == self._marker:
            self._ready.set()
            return

        for offset in range(0, max(1, len(text)), self._LINE_CHARS):
            end = offset + self._LINE_CHARS
            line: OutputLine = {
                "line": self._next_line, "stream": channel, "text": text[offset:end],
                "partial": partial or end < len(text),
            }
            size = len(json.dumps(line, ensure_ascii=False).encode("utf-8")) + 1
            self._lines.append((line, size))
            self._next_line += 1
            self._size += size
            while self._size > self._BUFFER_BYTES or len(self._lines) > self._BUFFER_LINES:
                _, removed = self._lines.popleft()
                self._size -= removed

        self._changed.set()

    def _snapshot(self, from_line: int | None, to_line: int | None, tail_lines: int | None,
                  max_lines: int) -> ShellOutput:
        first = self._lines[0][0]["line"] if self._lines else None
        last = self._lines[-1][0]["line"] if self._lines else None
        matches = [(line, size) for line, size in self._lines
                   if (from_line is None or line["line"] >= from_line)
                   and (to_line is None or line["line"] <= to_line)]
        selected: list[OutputLine] = []
        remaining = self._RESPONSE_BYTES
        limit = min(tail_lines, max_lines) if tail_lines is not None else max_lines
        ordered = reversed(matches) if tail_lines is not None else iter(matches)
        for line, size in ordered:
            if len(selected) == limit or size > remaining:
                break

            selected.append(line.copy())
            remaining -= size

        if tail_lines is not None:
            selected.reverse()

        next_cursor = selected[-1]["line"] + 1 if selected else (from_line or first or self._next_line)
        return {
            "reference_id": self.reference_id, "lines": selected, "next_cursor": next_cursor,
            "first_available_line": first, "last_available_line": last,
            "gap": first is not None and from_line is not None and from_line < first,
            "truncated": len(selected) < len(matches),
            "running": self._process.returncode is None and self._close_task is None,
            "returncode": self._process.returncode,
        }

    async def get_shell_type(self) -> ShellType:
        """
        查询当前终端类型。首次发送命令前调用，用返回值选择命令语法。
        :return: `powershell` 或 `bash`。
        """
        return self._shell_type

    async def write_stdin(self, text: str, newline: bool = True) -> ShellWriteResult:
        """
        写入当前 Shell 的 stdin，默认追加换行执行命令。
        :param text: 写入的文本，不能包含 Ctrl+C 控制字符。
        :param newline: 是否在文本末尾追加换行。
        :return: 会话引用 ID 和实际写入的字节数。返回结果不代表 stdout，需要通过 read_output 获取输出。
        """
        if not self._allowed():
            raise PermissionError("终端权限已撤销")

        if "\x03" in text:
            raise ValueError("write_stdin 不支持发送 Ctrl+C，关闭会话请使用 close()")

        data = (text + ("\n" if newline else "")).encode("utf-8")
        if len(data) > 64 * 1024:
            raise ValueError("单次终端输入超过 64 KiB")

        async with self._stdin_lock:
            stream = self._process.stdin
            if self._close_task is not None or self._process.returncode is not None or stream is None:
                raise RuntimeError("终端已关闭")

            stream.write(data)
            await asyncio.wait_for(stream.drain(), timeout=5)
            self._last_used = asyncio.get_running_loop().time()

        return {"reference_id": self.reference_id, "bytes_written": len(data)}

    async def read_output(
            self,
            from_line: int | None = None,
            to_line: int | None = None,
            tail_lines: int | None = None,
            max_lines: int = 100,
            timeout_seconds: float = 0,
    ) -> ShellOutput:
        """
        读取带行号的终端输出；读取不会消耗缓冲区。
        :param from_line: 起始行，包含。
        :param to_line: 截止行，包含。
        :param tail_lines: 取末尾 N 行，不能和起止行一起使用。
        :param max_lines: 单次最多返回行数，1 到 200。
        :param timeout_seconds: 没有结果时最多等待的秒数，0 到 30。
        :return: 会话引用 ID、输出行、下次游标、当前保留范围和运行状态。
        """
        if not self._allowed():
            raise PermissionError("终端权限已撤销")
        if not math.isfinite(timeout_seconds) or not 0 <= timeout_seconds <= 30 or not 1 <= max_lines <= 200:
            raise ValueError("等待时间或行数超过允许范围")
        if tail_lines is not None and (tail_lines < 1 or from_line is not None or to_line is not None):
            raise ValueError("tail_lines 必须为正数，且不能和起止行一起使用")
        if any(line is not None and line < 1 for line in (from_line, to_line)):
            raise ValueError("行号从 1 开始")
        if from_line is not None and to_line is not None and to_line < from_line:
            raise ValueError("截止行早于起始行")

        self._last_used = asyncio.get_running_loop().time()
        try:
            async with asyncio.timeout(timeout_seconds):
                while True:
                    output = self._snapshot(from_line, to_line, tail_lines, max_lines)
                    if output["lines"] or output["gap"] or not timeout_seconds or self._readers_finished == 2:
                        return output

                    self._changed.clear()
                    await self._changed.wait()

        except TimeoutError:
            return self._snapshot(from_line, to_line, tail_lines, max_lines)

    async def _publish_output(self) -> None:
        assert self._enqueue is not None
        acknowledged_line = 0
        while self._close_task is None and self._allowed():
            if self._mode == "interval":
                await asyncio.sleep(self._interval)

            elif self._next_line - 1 <= acknowledged_line:
                if self._readers_finished == 2:
                    return

                self._changed.clear()
                await self._changed.wait()
                await asyncio.sleep(0.25)

            else:
                await asyncio.sleep(0.25)

            if self._close_task is not None or not self._allowed():
                return
            if self._next_line - 1 <= acknowledged_line:
                if self._readers_finished == 2:
                    return

                continue

            output = self._snapshot(acknowledged_line + 1, None, self._notify_tail_lines, self._notify_tail_lines)
            if self._enqueue(
                skill_name="basic_ops", tool_name="open_shell",
                coalesce_key=self._coalesce_key, content={"type": "shell_output", **output},
            ):
                acknowledged_line = output["next_cursor"] - 1

    async def _watch_lifetime(self, expires_at: float) -> None:
        loop = asyncio.get_running_loop()
        while self._allowed():
            if self._container is not None and self._process.returncode is not None:
                break

            idle_expires_at = self._last_used + self._idle_seconds
            remaining = min(expires_at, idle_expires_at) - loop.time()
            if remaining <= 0:
                break

            await asyncio.sleep(min(1, remaining))

        await self.close()

    async def close(self) -> ShellCloseResult:
        """
        关闭终端，并停止输出采集与推送。已保留的输出仍可读取。
        :return: 会话引用 ID 和终端退出码。
        """
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._stop())

        await asyncio.shield(self._close_task)
        return {"reference_id": self.reference_id, "returncode": self._process.returncode}

    async def _stop(self) -> None:
        process = self._process
        try:
            if self._container is not None:
                assert self._pidfile is not None
                await self._container.stop_shell(self._pidfile)

            elif os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

            elif self._job is not None:
                self._job.Close()
                self._job = None

            elif process.returncode is None:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/PID", str(process.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()

            if process.stdin is not None:
                process.stdin.close()

            try:
                await asyncio.wait_for(process.wait(), timeout=3)
            except TimeoutError:
                pass

            if self._container is None and os.name == "posix":
                # 主 Shell 可能先退出，同组子进程仍可能在运行。
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            elif process.returncode is None:
                process.kill()

            if process.returncode is None:
                await asyncio.wait_for(process.wait(), timeout=3)

        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

            for task in self._background:
                if not task.done():
                    task.cancel()

            await asyncio.gather(*self._background, return_exceptions=True)
            self._changed.set()
            await self._released(self)
