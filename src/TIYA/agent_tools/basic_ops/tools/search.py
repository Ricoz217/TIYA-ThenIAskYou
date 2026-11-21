from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from collections import deque
from contextlib import ExitStack, suppress
from typing import Iterator, TypedDict

from .workspace import Workspace


class RgResult(TypedDict):
    stdout: str
    stderr: str
    exit_code: int
    truncated: bool


_SWITCHES = frozenset({
    "--files", "-l", "--files-with-matches", "-n", "--line-number", "-N", "--no-line-number",
    "-F", "--fixed-strings", "-i", "--ignore-case", "-s", "--case-sensitive", "-S", "--smart-case",
    "-v", "--invert-match", "-w", "--word-regexp", "-x", "--line-regexp", "-o", "--only-matching",
    "--hidden", "--no-ignore",
})
_VALUE_OPTIONS = {
    "-e": "--regexp", "--regexp": "--regexp",
    "-g": "--glob", "--glob": "--glob", "--iglob": "--iglob",
    "-t": "--type", "--type": "--type", "-T": "--type-not", "--type-not": "--type-not",
    "-A": "--after-context", "--after-context": "--after-context",
    "-B": "--before-context", "--before-context": "--before-context",
    "-C": "--context", "--context": "--context",
    "-m": "--max-count", "--max-count": "--max-count",
    "-d": "--max-depth", "--max-depth": "--max-depth",
    "--max-filesize": "--max-filesize",
}


def _search_options(args: list[str]) -> tuple[list[str], bool]:
    """解析常用 rg 搜索参数。程序、搜索路径和输出格式由后端提供。"""
    tokens = deque(args)
    options = []
    positionals = []
    explicit_pattern = False
    while tokens:
        arg = tokens.popleft()
        if arg == "--":
            positionals.extend(tokens)
            break

        if not arg.startswith("-") or arg == "-":
            positionals.append(arg)
            continue

        option, _, value = arg.partition("=") if arg.startswith("--") else (arg[:2], "", arg[2:])
        if option in _SWITCHES:
            if arg.startswith("--") and arg != option:
                raise ValueError(f"rg 选项不接受值：{option}")

            options.append(option)
            if value:
                tokens.appendleft("-" + value)

        elif option in _VALUE_OPTIONS:
            if arg == option:
                if not tokens:
                    raise ValueError(f"rg 选项缺少值：{option}")

                value = tokens.popleft()

            option = _VALUE_OPTIONS[option]
            options.append(f"{option}={value}")
            explicit_pattern |= option == "--regexp"

        else:
            raise ValueError(f"rg 不支持该搜索选项：{option}")

    list_files = "--files" in options
    if len(positionals) > 1 or (positionals and (explicit_pattern or list_files)):
        raise ValueError("请用 path 指定搜索路径，args 只接受 rg 选项和搜索表达式")

    if list_files and explicit_pattern:
        raise ValueError("rg --files 模式使用文件筛选选项")

    if positionals:
        options.append(f"--regexp={positionals[0]}")
    elif not (list_files or explicit_pattern):
        raise ValueError("请提供搜索表达式，或用 --files 查找文件名")

    return options, list_files or "-l" in options or "--files-with-matches" in options


def _kill(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()


async def _read_output(
    process: asyncio.subprocess.Process, stream: asyncio.StreamReader, limit: int,
) -> tuple[bytes, bool]:
    try:
        data = await stream.readexactly(limit + 1)
    except asyncio.IncompleteReadError as exc:
        return exc.partial, False

    _kill(process)
    # 进程已经被停止，排空剩余管道数据以完成回收。
    await stream.read()
    return data[:limit], True


def _records(data: bytes, paths_only: bool) -> Iterator[tuple[bytes, bytes]]:
    start = 0
    while (separator := data.find(b"\x00", start)) >= 0:
        name = data[start:separator]
        start = separator + 1
        if paths_only:
            yield name, b""
            continue

        end = data.find(b"\n", start)
        if end < 0:
            break

        yield name, b":" + data[start:end].rstrip(b"\r")
        start = end + 1


def _format_output(workspace: Workspace, data: bytes, paths_only: bool) -> str:
    paths: dict[bytes, str | None] = {}
    lines = []
    for raw_path, match in _records(data, paths_only):
        if raw_path not in paths:
            paths[raw_path] = None
            try:
                path = workspace.path(os.fsdecode(raw_path))
                with workspace.read(path):
                    paths[raw_path] = path.relative_to(workspace.root).as_posix()

            except (OSError, ValueError):
                pass

        path_name = paths[raw_path]
        if path_name is not None:
            lines.append(path_name + match.decode("utf-8", errors="replace") + "\n")

    return "".join(lines)


async def run_rg(workspace: Workspace, args: list[str], path: str) -> RgResult:
    options, paths_only = _search_options(args)
    target = workspace.path(path)
    executable = shutil.which("rg.exe" if os.name == "nt" else "rg")
    if executable is None:
        raise FileNotFoundError("找不到 rg 可执行文件，请安装 ripgrep")

    search_path = target.relative_to(workspace.root).as_posix()
    with ExitStack() as opened:
        if target.is_dir():
            opened.enter_context(workspace.directory(target))
        else:
            opened.enter_context(workspace.read(target))

        process = await asyncio.create_subprocess_exec(
            os.path.abspath(executable), "--no-config", "--no-follow", "--no-messages",
            "--no-ignore-parent", "--no-ignore-global",
            "--color=never", "--no-heading", "--with-filename", "--null", "--no-context-separator",
            *options, "--", f"./{search_path}",
            cwd=workspace.root, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        assert process.stdout is not None and process.stderr is not None
        try:
            async with asyncio.timeout(15):
                (output, output_cut), (errors, errors_cut) = await asyncio.gather(
                    _read_output(process, process.stdout, 32 * 1024),
                    _read_output(process, process.stderr, 4 * 1024),
                )
                exit_code = await process.wait()
        except (TimeoutError, asyncio.CancelledError):
            _kill(process)
            await process.communicate()
            raise

        stdout = await asyncio.to_thread(_format_output, workspace, output, paths_only)

    truncated = output_cut or errors_cut
    if not truncated and exit_code == 0 and not stdout:
        exit_code = 1

    return {
        "stdout": stdout, "stderr": errors.decode("utf-8", errors="replace"),
        "exit_code": exit_code, "truncated": truncated,
    }
