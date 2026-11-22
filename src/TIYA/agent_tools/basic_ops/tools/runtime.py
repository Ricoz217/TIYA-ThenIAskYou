from __future__ import annotations

import asyncio
import heapq
import math
import os
import re
import shutil
import stat
import time
from base64 import b64decode
from codecs import BOM_UTF8, getincrementaldecoder
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from threading import RLock
from typing import BinaryIO, Literal, TypedDict
from uuid import uuid4

import httpx
from PIL import Image, ImageOps

from TIYA.file_cache import add_file, add_file_async, get_file_path
from TIYA.llm.model import ImagePrompt, Prompts, TextPrompt
from TIYA.utils import resize_image_to_base64
from .search import RgResult, run_rg
from .shell import EventSink, ShellMode, ShellSession, _DockerSandbox
from .workspace import Workspace


TerminalMode = Literal["host", "docker", "disable"]
_DIFF_HUNK = re.compile(r"@@ -([0-9]+)(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@(?: .*)?")
_NO_FINAL_NEWLINE = r"\ No newline at end of file"


class FileLine(TypedDict):
    line: int
    text: str


class FileRead(TypedDict):
    path: str
    lines: list[FileLine]
    truncated: bool


class DirectoryEntry(TypedDict):
    name: str
    kind: Literal["directory", "file", "other"]


class DirectoryList(TypedDict):
    path: str
    entries: list[DirectoryEntry]
    truncated: bool


class DownloadResult(TypedDict):
    success: bool
    message: str
    status_code: int | Literal[""]
    path: str
    hash_name: str
    size: int | Literal[""]


class ImageReadResult(TypedDict):
    reference_id: str
    message: str


@dataclass(slots=True)
class _PendingImage:
    reference_id: str
    parts: list[tuple[str, int]]  # file_cache 哈希名与原始字节数。
    sent: int = 0


class BasicOps:
    """Agent 独有的 TEMP 工作区及终端会话，路径输入以工作区为基准。"""

    _TEXT_LIMIT = 1024 * 1024
    _READ_LIMIT = 16 * 1024
    _DOWNLOAD_LIMIT = 64 * 1024 * 1024
    _IMAGE_STATIC_LIMIT = 32 * 1024 * 1024
    _IMAGE_FRAME_LIMIT = 2 * 1024 * 1024
    _IMAGE_BATCH_BYTES = 48 * 1024 * 1024
    _MAX_SESSIONS = 4

    def __init__(
            self,
            workspace: Path,
            terminal_mode: TerminalMode,
            enqueue: EventSink | None,
    ):
        self._workspace = Workspace(workspace)
        self.terminal_mode = terminal_mode
        self._enqueue = enqueue
        self._file_lock = RLock()
        self._pending_images: list[_PendingImage] = []
        self._image_delivery_count = 0  # 正在发送的队列前缀，新加入的图片等待下一组。
        self._sessions: set[ShellSession] = set()
        self._docker_sandbox: _DockerSandbox | None = None
        self._launch_lock = asyncio.Lock()
        self._closing = False

    # =========================================================
    # 辅助接口，不直接暴露给 LLM
    # =========================================================

    def has_pending_images(self) -> bool:
        return bool(self._pending_images)

    def peek_image_batch(self) -> tuple[Prompts, int]:
        """预览下一批上下文及其图片块数。队列在请求成功后才推进。"""
        if not self._image_delivery_count:
            self._image_delivery_count = len(self._pending_images)

        delivery = self._pending_images[:self._image_delivery_count]
        total_stills = sum(len(image.parts) == 1 for image in delivery)
        sent_stills = sum(image.sent for image in delivery if len(image.parts) == 1)
        batch_stills = 0
        budget = self._IMAGE_BATCH_BYTES
        prompts = Prompts()
        count = 0
        for image in delivery:
            total_parts = len(image.parts)
            if image.sent == total_parts:
                continue

            parts = []
            for index in range(image.sent, total_parts):
                hash_name, size = image.parts[index]
                wire_size = 4 * ((size + 2) // 3)
                if wire_size > budget:
                    break

                # 每帧使用自己的缓存哈希，并用同一个名字关联动图。
                parts.append(ImagePrompt("user", hash_name=hash_name, name=image.reference_id))
                budget -= wire_size

            if not parts:
                if count and total_parts > 1:
                    prompts.append(TextPrompt("user", f"已发送 {image.sent} 帧，总共 {total_parts} 帧"))
                break

            count += len(parts)
            sent = image.sent + len(parts)
            if total_parts == 1:
                batch_stills += 1
            else:
                prompts.append(TextPrompt("user", f"已发送 {sent} 帧，总共 {total_parts} 帧"))

            prompts.append(parts)
            if sent < total_parts:
                break

        if count and total_stills and (sent_stills or batch_stills < total_stills):
            prompts.append(TextPrompt("user", f"已发送 {sent_stills + batch_stills} 张，总共 {total_stills} 张"))

        return prompts, count

    def confirm_image_batch(self, count: int) -> None:
        """按队首顺序确认已成功发送的图片块。"""
        delivery = self._pending_images[:self._image_delivery_count]
        for image in delivery:
            sent = min(count, len(image.parts) - image.sent)
            image.sent += sent
            count -= sent
            if not count:
                break

        if all(image.sent == len(image.parts) for image in delivery):
            del self._pending_images[:self._image_delivery_count]
            self._image_delivery_count = 0

    def _load_image_parts(self, path: str, hash_name: str) -> list[tuple[str, int]]:
        if path:
            with self._workspace.read(self._workspace.path(path)) as source:
                return self._prepare_image_parts(source)

        try:
            with get_file_path(hash_name).open("rb") as source:
                return self._prepare_image_parts(source, hash_name.lower())

        except FileNotFoundError:
            raise FileNotFoundError(f"file_cache 中找不到图片：{hash_name}") from None

        except OSError:
            raise OSError("无法读取 file_cache 图片") from None

    def _prepare_image_parts(self, source: BinaryIO, hash_name: str = "") -> list[tuple[str, int]]:
        try:
            with Image.open(source) as image:
                animated = getattr(image, "is_animated", False)
                if not animated and image.format in {"JPEG", "PNG", "WEBP"}:
                    size = os.fstat(source.fileno()).st_size
                    if size <= self._IMAGE_STATIC_LIMIT:
                        image.load()
                        if hash_name:
                            return [(hash_name, size)]

                        source.seek(0)
                        content = source.read(self._IMAGE_STATIC_LIMIT + 1)
                        if len(content) <= self._IMAGE_STATIC_LIMIT:
                            return [(self._cache_image_part(content), len(content))]

                parts = []
                limit = self._IMAGE_FRAME_LIMIT if animated else self._IMAGE_STATIC_LIMIT
                first_frame = int(image.format == "PNG" and bool(image.info.get("default_image")))
                for index in range(first_frame, getattr(image, "n_frames", 1)):
                    image.seek(index)
                    content = self._encode_image_part(image, limit)
                    parts.append((self._cache_image_part(content), len(content)))

                return parts

        except (OSError, EOFError, Image.DecompressionBombError):
            raise ValueError("文件不是有效图片，或图片无法解码") from None

    @staticmethod
    def _cache_image_part(content: bytes) -> str:
        try:
            return add_file(content, "IMAGE")
        except OSError:
            raise RuntimeError("无法写入图片缓存") from None

    @staticmethod
    def _encode_image_part(image: Image.Image, limit: int) -> bytes:
        with ImageOps.exif_transpose(image) as oriented:
            has_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
            output_format = "PNG" if has_alpha else "JPEG"
            with oriented.convert("RGBA" if has_alpha else "RGB") as frame, BytesIO() as output:
                frame.save(output, format=output_format, quality=92)
                if output.tell() <= limit:
                    return output.getvalue()

                (compressed,) = resize_image_to_base64(
                    output, max_file_size_mb=limit / (1024 * 1024), output_format=output_format,
                    min_quality=70, resize_attempts=8, resize_factor=0.7,
                )
                return b64decode(compressed)

    @staticmethod
    def _apply_diff(original: str, patch: str) -> str:
        source = StringIO(original).readlines()
        first_terminated_line = next((line for line in source if line.endswith("\n")), "")
        newline = "\r\n" if first_terminated_line.endswith("\r\n") else "\n"
        diff = patch.replace("\r\n", "\n").removesuffix("\n").split("\n")
        result: list[str] = []
        cursor = 0
        index = 0
        while index < len(diff):
            header = _DIFF_HUNK.fullmatch(diff[index])
            if header is None:
                raise ValueError(f"补丁第 {index + 1} 行需要 @@ 段头")

            old_line, old_length, new_line, new_length = header.groups()
            old_count = int(old_length or "1")
            new_count = int(new_length or "1")
            # 长度为零的范围表示插入点或删除点，行号指向该位置之前的行。
            old_start = int(old_line) - (1 if old_count else 0)
            new_start = int(new_line) - (1 if new_count else 0)
            old_end = old_start + old_count
            if old_start < cursor or old_end > len(source):
                raise ValueError(f"补丁段超出原文件范围或与前一段重叠：{header[0]}")

            result.extend(source[cursor:old_start])
            if new_start != len(result):
                raise ValueError(f"补丁段的新行号与前面的修改不一致：{header[0]}")

            cursor = old_start
            index += 1
            while index < len(diff) and not diff[index].startswith("@@"):
                line = diff[index]
                if not line or line[0] not in " -+":
                    raise ValueError(f"补丁第 {index + 1} 行必须以空格、- 或 + 开头")

                kind, content = line[0], line[1:]
                index += 1
                no_newline = index < len(diff) and diff[index] == _NO_FINAL_NEWLINE
                if no_newline:
                    index += 1

                if kind == "+":
                    result.append(content if no_newline else content + newline)
                    continue

                if cursor >= old_end:
                    raise ValueError(f"补丁段的原文件行数超过段头声明：{header[0]}")

                current = source[cursor]
                if current.removesuffix("\r\n").removesuffix("\n") != content or (no_newline and current.endswith("\n")):
                    raise ValueError(f"补丁在原文件第 {cursor + 1} 行不匹配")

                if kind == " ":
                    result.append(current)

                cursor += 1

            if cursor != old_end or len(result) - new_start != new_count:
                raise ValueError(f"补丁段的行数与段头声明不一致：{header[0]}")

        result.extend(source[cursor:])
        if any(not line.endswith("\n") for line in result[:-1]):
            raise ValueError("只有文件最后一行可以没有换行符")

        return "".join(result)

    # =========================================================
    # 基础能力工具，直接暴露给 LLM
    # =========================================================

    def list_dir(self, path: str = ".", limit: int = 100) -> DirectoryList:
        """
        列出当前工作区下的指定目录列表，工作区根目录为 `.`。
        :param path: 工作区内的相对目录路径，默认为 `.`。
        :param limit: 最多列出的条目数，1 到 500。
        :return: 操作结果字典，`path` 为相对工作区的目录路径，`truncated` 代表结果是否有截断。
        """
        if not 1 <= limit <= 500:
            raise ValueError("limit 必须在 1 到 500 之间")

        target = self._workspace.path(path)
        result: list[DirectoryEntry] = []
        with (
            self._workspace.directory(target) as parent,
            os.scandir(target if parent is None else parent) as listing,
        ):
            entries = heapq.nsmallest(limit + 1, listing, key=lambda item: item.name.casefold())
            for entry in entries[:limit]:
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue

                kind: Literal["directory", "file", "other"] = "other"
                if not getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                    if stat.S_ISDIR(info.st_mode):
                        kind = "directory"
                    elif stat.S_ISREG(info.st_mode):
                        kind = "file"

                result.append({"name": entry.name, "kind": kind})

        return {
            "path": target.relative_to(self._workspace.root).as_posix(),
            "entries": result,
            "truncated": len(entries) > limit,
        }

    async def rg(self, args: list[str], path: str = ".") -> RgResult:
        """
        用 ripgrep 递归查找工作区文件名或文本内容。
        :param args: rg 参数列表。例如 ["--files", "-g", "*.png"] 或 ["-nF", "关键词"]。
            支持常用的匹配、glob、文件类型、上下文和搜索深度选项。搜索路径填 path。
        :param path: 工作区内的文件或目录路径，默认为工作区根目录。
        :return: stdout、stderr、exit_code、truncated。未截断时，退出码 1 表示没有匹配。
        """
        return await run_rg(self._workspace, args, path)

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 100) -> FileRead:
        """
        读取工作区内的 UTF-8 文本，忽略文件开头的 BOM，单次最多返回 16 KiB 文本。
        :param path: 文件相对路径，工作区根目录为 `.`。
        :param start_line: 从该行读取，第一行为 1。
        :param max_lines: 最大返回行数，1 到 500。
        :return: 成功: 操作结果字典; 失败: 抛出异常
        """
        if start_line < 1 or not 1 <= max_lines <= 500:
            raise ValueError("start_line 必须为正数，max_lines 必须在 1 到 500 之间")

        target = self._workspace.path(path)
        relative_path = target.relative_to(self._workspace.root).as_posix()
        lines: list[FileLine] = []
        remaining = self._READ_LIMIT
        truncated = False
        with self._workspace.read(target) as stream:
            for number in range(1, start_line + max_lines):
                line = stream.readline(self._TEXT_LIMIT + 1)
                if not line:
                    break

                line_too_long = len(line) > self._TEXT_LIMIT
                if number < start_line:
                    if line_too_long:
                        truncated = True
                        break

                    continue

                if number == 1:
                    line = line.removeprefix(BOM_UTF8)

                truncated = line_too_long or len(line) > remaining
                if truncated and not remaining:
                    break

                try:
                    if truncated:
                        # 截断可能切在一个 UTF-8 字符中间，仍要检查前面完整的字节。
                        text = getincrementaldecoder("utf-8")().decode(line[:remaining], final=False)
                    else:
                        text = line.decode("utf-8")

                except UnicodeDecodeError as exc:
                    raise ValueError(f"无法按 UTF-8 读取「{relative_path}」第 {number} 行，请检查文件编码") from exc

                lines.append({"line": number, "text": text.rstrip("\r\n")})
                if truncated:
                    break

                remaining -= len(line)

            else:
                truncated = bool(stream.read(1))

        return {
            "path": relative_path,
            "lines": lines,
            "truncated": truncated,
        }

    def write_file(self, path: str, content: str, overwrite: bool = False) -> str:
        """
        创建一个工作区下的文本文件并写入内容。
        :param path: 文件相对路径，工作区根目录为 `.`。
        :param content: 完整文件内容。
        :param overwrite: 是否允许覆盖已有文件，若为 False 且文件已存在，则抛出异常。
        :return: 成功: 写入的文件的相对路径; 失败: 抛出异常
        """
        data = content.encode("utf-8")
        if len(data) > self._TEXT_LIMIT:
            raise ValueError("文本文件超过 1 MiB")

        target = self._workspace.path(path)
        with self._file_lock, self._workspace.write(target, overwrite) as output:
            output.write(data)

        return target.relative_to(self._workspace.root).as_posix()

    def edit_file(self, path: str, patch: str) -> str:
        """
        按行号对现有文件应用 unified diff。旧行和上下文全部匹配后才写入文件。
        UTF-8 BOM 不参与匹配，写回时保留原文件的 BOM。
        文件必须存在，否则抛出异常
        :param path: 文件相对路径，工作区根目录为 `.`。
        :param patch: 传入一个或多个补丁段，从 @@ 开始，省略文件头和代码围栏。
            段头格式为 @@ -旧起始行,旧行数 +新起始行,新行数 @@。行号从 1 开始。
            空格开头是上下文，- 开头是删除行，+ 开头是新增行。旧行数统计上下文和删除行，新行数统计上下文和新增行。
            行数为 1 时可省略 ,1。行数为 0 时，起始行填变更点前的行号，文件开头填 0。
            例如 "@@ -12,1 +12,2 @@\\n-旧内容\\n+新内容第一行\\n+新内容第二行"。
        :return: 成功: 已编辑文件的相对; 失败: 抛出异常。
        """
        target = self._workspace.path(path)
        if not target.is_file():
            raise FileNotFoundError(f"文件 {target.relative_to(self._workspace.root).as_posix()} 不存在")

        with self._file_lock:
            with self._workspace.read(target) as stream:
                data = stream.read(self._TEXT_LIMIT + 1)

            if len(data) > self._TEXT_LIMIT:
                raise ValueError("文本文件超过 1 MiB")

            edited = self._apply_diff(data.decode("utf-8-sig"), patch)
            if data.startswith(BOM_UTF8):
                edited = "\ufeff" + edited

            return self.write_file(str(target), edited, overwrite=True)

    def delete_file(self, path: str, directory_mode: bool = False) -> str:
        """
        删除工作区内的文件。显式开启目录模式后可以递归删除子目录及其内容。
        :param path: 文件或子目录的工作区相对路径，工作区根目录为 `.`。
        :param directory_mode: 默认为 False。删除目录必须显式传入 True。
        :return: 成功: 已删除的文件或目录的工作区相对路径; 失败: 抛出异常
        """
        with self._file_lock:
            target = self._workspace.path(path)
            self._workspace.delete_file(target, directory_mode=directory_mode)

        return target.relative_to(self._workspace.root).as_posix()

    def move_file(self, source: str, target: str, overwrite: bool = False) -> str:
        """
        移动或重命名工作区内的文件/目录。
        :param source: 源文件或目录的工作区相对路径，工作区根目录为 `.`。
        :param target: 完整的目标相对路径，包含新的文件名或目录名。
        :param overwrite: 是否允许文件覆盖已有普通文件。移动目录时目标必须不存在。
        :return: 成功: 目标的工作区相对路径; 失败: 抛出异常
        """
        with self._file_lock:
            source_path = self._workspace.path(source)
            target_path = self._workspace.path(target)
            self._workspace.move_file(source_path, target_path, overwrite)

        return target_path.relative_to(self._workspace.root).as_posix()

    def copy_file(self, source: str, target: str, overwrite: bool = False) -> str:
        """
        复制工作区内的文件或递归复制目录，保留源文件。
        :param source: 源文件或目录的工作区相对路径，工作区根目录为 `.`。
        :param target: 完整的目标相对路径，包含新的文件名或目录名。
        :param overwrite: 是否允许文件覆盖已有普通文件。复制目录时目标必须不存在。
        :return: 成功: 目标的工作区相对路径; 失败: 抛出异常
        """
        with self._file_lock:
            source_path = self._workspace.path(source)
            target_path = self._workspace.path(target)
            self._workspace.copy_file(source_path, target_path, overwrite)

        return target_path.relative_to(self._workspace.root).as_posix()

    async def add_cache_file(self, path: str) -> str:
        """
        将工作区下的指定文件存入共享 file_cache。
        :param path: 本地文件的相对路径，工作区根目录为 `.`。
        :return: 成功: hash_name 引用字符串; 失败: 抛出异常。
        """
        target = self._workspace.path(path)

        def read_for_cache() -> bytes:
            with self._workspace.read(target) as stream:
                return stream.read(self._DOWNLOAD_LIMIT + 1)

        data = await asyncio.to_thread(read_for_cache)
        if len(data) > self._DOWNLOAD_LIMIT:
            raise ValueError("入库文件超过 64 MiB")

        return await add_file_async(data)

    def export_cache_file(self, hash_name: str, path: str, overwrite: bool = False) -> str:
        """
        从共享 file_cache 复制文件到当前工作区指定文件。
        :param hash_name: 缓存文件的 hash_name。
        :param path: 本地文件的相对路径，工作区根目录为 `.`。
        :param overwrite: 是否允许覆盖已有普通文件，默认为 False。
        :return: 成功: 导出文件的相对路径; 失败: 抛出异常
        """
        target = self._workspace.path(path)
        try:
            cached_file = get_file_path(hash_name).open("rb")
        except FileNotFoundError:
            raise FileNotFoundError(f"file_cache 中找不到文件：{hash_name}") from None
        except OSError as exc:
            raise OSError(f"无法打开 file_cache 文件（{type(exc).__name__}）") from None

        with cached_file, self._file_lock, self._workspace.write(target, overwrite, regular_only=True) as output:
            shutil.copyfileobj(cached_file, output)

        return target.relative_to(self._workspace.root).as_posix()

    async def read_image(self, path: str = "", hash_name: str = "") -> ImageReadResult:
        """
        读取图片，返回 reference_id，并传入上下文。相对路径与 hash_name 二选一。
        :param path: 工作区内的图片文件相对路径。
        :param hash_name: 共享 file_cache 的 hash_name。
        :return: 成功: 操作结果字典; 失败: 抛出异常。
        """
        if bool(path) == bool(hash_name):
            raise ValueError("path 与 hash_name 必须二选一")

        parts = await asyncio.to_thread(self._load_image_parts, path, hash_name)
        reference_id = uuid4().hex
        self._pending_images.append(_PendingImage(reference_id, parts))
        return {"reference_id": reference_id, "message": "图片已放入上下文"}


    def download_file(
            self,
            url: str,
            path: str | None = None,
            overwrite: bool = False,
            to_cache: bool = False,
    ) -> DownloadResult:
        """
        下载已知的 HTTP(S) 直链到工作区指定文件，或直接存入共享 file_cache，单个文件最大 64 MiB。
        :param url: 文件直链。
        :param path: 文件相对路径，工作区根目录为 `.`。
        :param overwrite: 保存到工作区时是否允许覆盖同名文件。
        :param to_cache: 为 True 时直接存入 file_cache，返回 hash_name，并且不会在工作区下创建文件。
        :return: 成功时返回下载信息，失败时抛出携带结果字典的异常。
        """
        result = DownloadResult(
            success=False,
            message="下载失败",
            status_code="",
            path="",
            hash_name="",
            size="",
        )
        size = 0
        deadline = time.monotonic() + 120
        buffer = None
        cache_data = None
        target = None
        try:
            source = httpx.URL(url)
            if source.scheme not in {"http", "https"} or not source.host or source.username or source.password:
                raise ValueError("需要不含凭据的 HTTP(S) URL")

            if to_cache:
                buffer = BytesIO()
                destination = buffer
            else:
                if not path:
                    raise ValueError("保存到工作区时必须提供 path")

                target = self._workspace.path(path)
                destination = self._workspace.write(target, overwrite)

            with (
                destination as output,
                httpx.Client(timeout=30, follow_redirects=True, max_redirects=5) as client,
                client.stream("GET", source) as response,
            ):
                result["status_code"] = response.status_code
                response.raise_for_status()
                try:
                    declared_size = int(response.headers.get("Content-Length", ""))
                except ValueError:
                    declared_size = 0

                if declared_size > self._DOWNLOAD_LIMIT:
                    raise ValueError("服务器声明的文件大小超过 64 MiB")

                for chunk in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise TimeoutError("下载超过 120 秒")

                    size += len(chunk)
                    if size > self._DOWNLOAD_LIMIT:
                        raise ValueError("下载文件超过 64 MiB")

                    output.write(chunk)

                if buffer is not None:
                    cache_data = buffer.getvalue()

        except httpx.InvalidURL as exc:
            result["message"] = "需要不含凭据的 HTTP(S) URL"
            raise ValueError(result) from exc

        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            result["message"] = f"下载失败，服务器返回 HTTP {status}"
            if status in (408, 429) or exc.response.is_server_error:
                raise RuntimeError(result) from exc

            raise ValueError(result) from exc

        except httpx.TimeoutException as exc:
            result["message"] = "下载请求超时"
            raise RuntimeError(result) from exc

        except httpx.RequestError as exc:
            result["message"] = f"下载请求失败（{type(exc).__name__}）"
            raise RuntimeError(result) from exc

        except (OSError, RuntimeError, ValueError) as exc:
            result["message"] = f"下载失败（{type(exc).__name__}）：{exc}"
            if isinstance(exc, (ValueError, PermissionError, FileExistsError, IsADirectoryError, NotADirectoryError)):
                raise ValueError(result) from exc

            raise RuntimeError(result) from exc

        if cache_data is not None:
            try:
                result["hash_name"] = add_file(cache_data)
            except Exception as exc:
                result["message"] = f"写入 file_cache 失败（{type(exc).__name__}）"
                raise RuntimeError(result) from exc

            result["message"] = "文件已下载并存入 file_cache"
        else:
            assert target is not None
            result["path"] = target.relative_to(self._workspace.root).as_posix()
            result["message"] = "文件已下载到工作区"

        result["size"] = size
        result["success"] = True
        return result

    async def open_shell(
            self,
            cwd: str = ".",
            output_mode: ShellMode = "manual",
            interval_seconds: float = 15,
            notify_tail_lines: int = 50,
            ttl_seconds: float = 900,
    ) -> ShellSession:
        """
        开启一个新终端，返回一个终端对象，需使用对象工具支持来操控。
        :param cwd: 相对路径，默认为工作区根目录。
        :param output_mode: manual 手动读取；on_output 有输出时通知；interval 定期检查。
        :param interval_seconds: interval 模式检查周期，单位秒，1 到 3600。
        :param notify_tail_lines: 每条主动通知最多保留多少行，1 到 200。
        :param ttl_seconds: 从终端就绪到触发自动关闭的秒数，默认 900。必须为有限正数，读写不会续期。
        :return: 成功: 可供对象工具调用的终端对象 object_id; 失败: 抛出异常。
        """
        if output_mode not in ("manual", "on_output", "interval"):
            raise ValueError("无效的终端输出模式")
        if not 1 <= interval_seconds <= 3600 or not 1 <= notify_tail_lines <= 200:
            raise ValueError("通知间隔或行数超过允许范围")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须为有限正数")

        async with self._launch_lock:
            backend = self.terminal_mode
            if self._closing or backend == "disable":
                raise PermissionError("当前 Agent 未启用终端")
            if len(self._sessions) >= self._MAX_SESSIONS:
                raise RuntimeError("终端会话已达上限，请先关闭闲置会话")

            target = self._workspace.path(cwd).resolve()
            if not target.is_dir():
                raise NotADirectoryError(target)

            container = None
            if backend == "docker":
                if self._docker_sandbox is not None and not self._docker_sandbox.running:
                    await self._docker_sandbox.close()
                    self._docker_sandbox = None

                if self._docker_sandbox is None:
                    self._docker_sandbox = await _DockerSandbox.start(self._workspace.root)

                container = self._docker_sandbox

            try:
                session = await ShellSession._start(
                    self._workspace.root, target, backend, output_mode, interval_seconds, notify_tail_lines, 900,
                    self._enqueue, released=self._release_session, ttl_seconds=ttl_seconds,
                    allowed=lambda: self.terminal_mode == backend, container=container,
                )

            except (Exception, asyncio.CancelledError) as exc:
                if container is not None:
                    try:
                        await self._close_unused_sandbox()
                    except Exception as cleanup_error:
                        exc.add_note(str(cleanup_error))

                raise

            self._sessions.add(session)
            return session

    async def _release_session(self, session: ShellSession) -> None:
        if session._container is None:
            self._sessions.discard(session)
            return

        if session not in self._sessions:
            return

        async with self._launch_lock:
            self._sessions.discard(session)
            await self._close_unused_sandbox()

    async def _close_unused_sandbox(self) -> None:
        container = self._docker_sandbox
        if container is not None and all(session._container is not container for session in self._sessions):
            await container.close()
            self._docker_sandbox = None

    async def close(self) -> None:
        self._closing = True
        async with self._launch_lock:
            sessions = tuple(self._sessions)

        try:
            await asyncio.gather(*(session.close() for session in sessions))

        finally:
            async with self._launch_lock:
                if self._docker_sandbox is not None:
                    await self._docker_sandbox.close()
                    self._docker_sandbox = None
