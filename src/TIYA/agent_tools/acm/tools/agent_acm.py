"""每个 Agent 的 ACM 笔记、持久化和快照交付。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TypedDict

from TIYA.LLM_connect import Context, TextPrompt
from TIYA.executor import AGENT_EXECUTOR
from TIYA.llm.usage import estimate


_ACM_DIGEST = "tiya_acm_digest"
_HEADER = "# ACM"
_EMPTY_DOCUMENT = f"{_HEADER}\n"


@dataclass(frozen=True, slots=True)
class ACMSnapshot:
    """可以直接注入 Context 的 Markdown 及其内容指纹。"""

    markdown: str
    digest: str


class ACMMutationResult(TypedDict):
    key: str
    changed: bool
    markdown: str


class ACMClearResult(TypedDict):
    changed: bool
    deleted: int
    markdown: str


@dataclass(frozen=True, slots=True)
class _Notebook:
    notes: dict[str, str]
    snapshot: ACMSnapshot


class AgentACM:
    """每个 Agent 一个实例。写磁盘成功后发布新的不可变快照。"""

    def __init__(
            self,
            data_path: Path,
            *,
            max_tokens: int = 2000,
            offload: Callable[..., Awaitable] | None = None,
    ):
        self._offload = offload
        self.path = data_path / "acm.md"
        self.max_tokens = max_tokens
        self._notebook: _Notebook | None = None
        self._write_lock = Lock()

    async def load(self) -> ACMSnapshot:
        """首次从磁盘加载笔记。文件不存在时返回空快照，后续调用读取内存。"""
        notebook = self._notebook
        if notebook is not None:
            return notebook.snapshot

        return await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, self._load)

    def snapshot(self) -> ACMSnapshot:
        """读取最近一次成功提交的快照。启动时先调用 load()。"""
        notebook = self._notebook
        if notebook is None:
            raise RuntimeError("ACM 尚未加载")

        return notebook.snapshot

    async def set_note(self, key: str, text: str) -> ACMMutationResult:
        """
        创建或更新当前 Agent 的一条 ACM 笔记。同名键覆盖正文，其他条目原样保留。
        :param key: 笔记标题，单行且非空。更新时沿用已有键。
        :param text: 非空 Markdown 正文。一级和二级标题用于笔记本结构，正文可用三级及更深标题。
        :return: 返回 key、changed 和操作后的整本 Markdown（markdown）。内容相同时 changed 为 false，仍返回全本。超出笔记本预算时抛出错误。
        """
        key = _note_key(key)
        text = _note_text(text)
        return await self._write(self._change, key, text)

    async def delete_note(self, key: str) -> ACMMutationResult:
        """
        删除当前 Agent ACM 中指定键的笔记。
        :param key: 已有笔记的标题。只删除这一条。
        :return: 返回 key、changed 和操作后的整本 Markdown（markdown）。找不到该键时 changed 为 false，仍返回全本。
        """
        key = _note_key(key)
        return await self._write(self._change, key, None)

    async def read_note(self) -> str:
        """
        读取当前 Agent 已保存的全部 ACM 笔记。
        :return: 完整 Markdown 字符串，包含 `# ACM` 标题和所有条目。笔记为空时只返回标题。
        """
        return (await self.load()).markdown

    async def clear_note(self) -> ACMClearResult:
        """
        清空当前 Agent 的 ACM 笔记本，一次删除全部条目并保存空笔记本。
        :return: 返回 changed、删除的条目数 deleted 和清空后的完整 markdown。原本为空时 changed 为 false，deleted 为 0，仍返回完整 markdown。
        """
        return await self._write(self._clear)

    async def _write(self, function: Callable, *args):
        if self._offload is not None:
            return await self._offload(function, *args)

        return await asyncio.get_running_loop().run_in_executor(AGENT_EXECUTOR, function, *args)

    def _load(self) -> ACMSnapshot:
        with self._write_lock:
            return self._load_locked().snapshot

    def _load_locked(self) -> _Notebook:
        notebook = self._notebook
        if notebook is None:
            try:
                markdown = self.path.read_text(encoding="utf-8-sig")

            except FileNotFoundError:
                markdown = ""

            notes = _parse_notes(markdown)
            notebook = self._build_notebook(notes)
            self._notebook = notebook

        return notebook

    def _change(self, key: str, text: str | None) -> ACMMutationResult:
        # 同一工作线程负责写入和发布。调用方取消等待时，已开始的写入仍能完整收尾。
        with self._write_lock:
            current = self._load_locked()
            if current.notes.get(key) == text:
                return {"key": key, "changed": False, "markdown": current.snapshot.markdown}

            notes = current.notes.copy()
            if text is None:
                del notes[key]

            else:
                notes[key] = text

            updated = self._commit_notes(notes)

        return {"key": key, "changed": True, "markdown": updated.markdown}

    def _clear(self) -> ACMClearResult:
        with self._write_lock:
            current = self._load_locked()
            deleted = len(current.notes)
            snapshot = self._commit_notes({}) if deleted else current.snapshot

        return {"changed": bool(deleted), "deleted": deleted, "markdown": snapshot.markdown}

    def _commit_notes(self, notes: dict[str, str]) -> ACMSnapshot:
        updated = self._build_notebook(notes)
        _atomic_write(self.path, updated.snapshot.markdown)
        self._notebook = updated
        return updated.snapshot

    def _build_notebook(self, notes: dict[str, str]) -> _Notebook:
        sections = [_HEADER, *(f"## {key}\n\n{text}" for key, text in notes.items())]
        markdown = "\n\n".join(sections) + "\n"
        cost = estimate(Context(TextPrompt("user", _prompt_text(markdown))))["input"]
        if cost > self.max_tokens:
            raise ValueError(f"ACM 总量超过 {self.max_tokens} token，当前内容需要 {cost} token")

        digest = sha256(markdown.encode("utf-8")).hexdigest()
        return _Notebook(notes, ACMSnapshot(markdown, digest))


def build_acm_prompt(snapshot: ACMSnapshot, *, heading: str = _HEADER) -> TextPrompt:
    """把完整 ACM 快照放入新窗口的初始化消息。"""
    prompt = TextPrompt("user", _prompt_text(snapshot.markdown).replace(_HEADER, heading, 1))
    prompt.native[_ACM_DIGEST] = snapshot.digest
    return prompt


def _prompt_text(markdown: str) -> str:
    if markdown == _EMPTY_DOCUMENT:
        return f"{_HEADER}\n\n（暂无笔记）"

    return markdown.rstrip("\n")


def _note_key(key: str) -> str:
    key = key.strip()
    if len(key.splitlines()) != 1:
        raise ValueError("ACM 笔记标题必须是非空单行")

    return key


def _note_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("ACM 笔记正文不能为空")

    if any(line.startswith(("# ", "## ")) for line in text.splitlines()):
        raise ValueError("ACM 笔记正文只能使用三级及更深标题")

    return text


def _parse_notes(markdown: str) -> dict[str, str]:
    if not markdown.strip():
        return {}

    heading, _, body = markdown.strip().partition("\n")
    preamble, *sections = re.split(r"(?m)^## ", body)
    if heading.rstrip() != _HEADER or preamble.strip():
        raise ValueError("acm.md 必须以 # ACM 开头，并用二级标题分隔笔记")

    notes = {}
    for section in sections:
        key, _, text = section.partition("\n")
        key = _note_key(key)
        if key in notes:
            raise ValueError(f"acm.md 有重复的笔记标题: {key}")

        notes[key] = _note_text(text)

    return notes


def _atomic_write(path: Path, markdown: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(markdown)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)
        temporary = None

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
