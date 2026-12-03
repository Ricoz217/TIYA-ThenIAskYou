import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest
from PIL import Image

import TIYA.agent.agent as agent_module
import TIYA.agent.agent_runtime as agent_runtime
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_runtime import Worker
from TIYA.agent.agent_skill import SkillManager
from TIYA.agent.agent_structure import AgentTaskQueue, TaskStatus
import TIYA.agent.agent_object_tool as object_tools
import TIYA.agent.group_chat_agent as group_chat
from TIYA.agent_tools.basic_ops.tools.runtime import BasicOps
from TIYA.agent_tools.basic_ops.tools.shell import ShellSession, _docker_shell_user, docker_argv
from TIYA.agent_tools.basic_ops.tools.workspace import Workspace
from TIYA.config import ConfigObserver
from TIYA.LLM_connect import Context, ImagePrompt, Prompts, SystemPrompt, TextPrompt, ToolCall


def test_workspace_operations_reject_outside_paths(tmp_path):
    root = tmp_path / "temp"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")
    tools = BasicOps(root, "disable", None)
    assert tools.write_file(str(root / "draft.txt"), "one\ntwo\n") == "draft.txt"
    assert tools.edit_file("draft.txt", "@@ -2 +2 @@\n-two\n+three\n") == "draft.txt"
    result = tools.read_file(str(root / "draft.txt"), start_line=2)
    assert result["path"] == "draft.txt"
    assert result["lines"] == [{"line": 2, "text": "three"}]
    assert [entry["name"] for entry in tools.list_dir()["entries"]] == ["draft.txt"]
    with pytest.raises(FileExistsError):
        tools.write_file("draft.txt", "different")

    for path in (str(outside), "../outside.txt"):
        with pytest.raises(PermissionError):
            tools.delete_file(path)

    assert outside.read_text(encoding="utf-8") == "untouched"
    assert tools.delete_file("draft.txt") == "draft.txt"
    assert tools.list_dir()["entries"] == []


@pytest.mark.skipif(shutil.which("rg.exe" if os.name == "nt" else "rg") is None, reason="rg executable is unavailable")
def test_rg_searches_names_and_contents_without_a_terminal(tmp_path):
    root = tmp_path / "temp"
    images = root / "images"
    images.mkdir(parents=True)
    (images / "dragon.png").write_bytes(b"image")
    (images / "other.jpg").write_bytes(b"image")
    (images / "notes.txt").write_text("unrelated\nDRAGON profile\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("dragon outside", encoding="utf-8")
    os.link(outside, images / "alias.txt")
    ops = BasicOps(root, "disable", None)

    names = asyncio.run(ops.rg(["--files", "-g", "*dragon*"], path="images"))
    assert names == {"stdout": "images/dragon.png\n", "stderr": "", "exit_code": 0, "truncated": False}
    content = asyncio.run(ops.rg(["-niF", "dragon"], path="images"))
    assert content == {"stdout": "images/notes.txt:2:DRAGON profile\n", "stderr": "", "exit_code": 0, "truncated": False}
    missing = asyncio.run(ops.rg(["-F", "outside"], path="images"))
    assert missing == {"stdout": "", "stderr": "", "exit_code": 1, "truncated": False}

    (images / "large.txt").write_text("dragon\n" * 6000, encoding="utf-8")
    limited = asyncio.run(ops.rg(["-F", "dragon"], path="images/large.txt"))
    assert limited["truncated"] is True
    assert len(limited["stdout"].encode("utf-8")) <= 32 * 1024
    assert set(limited["stdout"].splitlines()) == {"images/large.txt:dragon"}


@pytest.mark.parametrize("args", [
    ["--pre=anything", "pattern"], ["-L", "pattern"], ["-f", "patterns.txt"],
    ["-n", "pattern", "../outside.txt"], ["--files", "../outside.txt"],
])
def test_rg_rejects_nonsearch_flags_and_paths_in_args(tmp_path, args):
    with pytest.raises(ValueError):
        asyncio.run(BasicOps(tmp_path, "disable", None).rg(args))


def test_rg_rejects_path_outside_workspace(tmp_path):
    root = tmp_path / "temp"
    root.mkdir()
    ops = BasicOps(root, "disable", None)
    with pytest.raises(PermissionError):
        asyncio.run(ops.rg(["--files"], path=".."))


def test_delete_file_requires_confirmation_before_removing_a_directory(tmp_path):
    target = tmp_path / "drafts" / "archive"
    nested = target / "notes" / "keep.txt"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"keep")
    tools = BasicOps(tmp_path, "disable", None)

    for options in ({}, {"directory_mode": False}):
        with pytest.raises(IsADirectoryError, match="directory_mode=True"):
            tools.delete_file("drafts/archive", **options)

    assert nested.read_bytes() == b"keep"
    assert tools.delete_file("drafts/archive", directory_mode=True) == "drafts/archive"
    assert not target.exists()
    assert (tmp_path / "drafts").is_dir()


def test_delete_directory_mode_keeps_the_workspace_boundary(tmp_path):
    root = tmp_path / "temp"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    tools = BasicOps(root, "disable", None)

    with pytest.raises(IsADirectoryError):
        tools.delete_file(".", directory_mode=True)

    with pytest.raises(PermissionError):
        tools.delete_file("../outside", directory_mode=True)

    assert root.is_dir()
    assert outside.is_dir()


@pytest.mark.parametrize("tool_name", ["move_file", "copy_file"])
def test_file_transfer_returns_relative_target_and_only_overwrites_on_request(tmp_path, tool_name):
    tools = BasicOps(tmp_path, "disable", None)
    transfer = getattr(tools, tool_name)
    source = tmp_path / "draft.bin"
    target = tmp_path / "archive" / "final.bin"
    source.write_bytes(b"\x00\xffdraft")

    assert transfer("draft.bin", str(target)) == "archive/final.bin"
    assert target.read_bytes() == b"\x00\xffdraft"
    assert source.exists() == (tool_name == "copy_file")

    source.write_bytes(b"revised")
    with pytest.raises(FileExistsError) as error:
        transfer("draft.bin", "archive/final.bin")

    assert str(tmp_path).casefold() not in str(error.value).casefold()
    assert source.read_bytes() == b"revised"
    assert target.read_bytes() == b"\x00\xffdraft"

    assert transfer("draft.bin", "archive/final.bin", overwrite=True) == "archive/final.bin"
    assert target.read_bytes() == b"revised"
    assert source.exists() == (tool_name == "copy_file")


@pytest.mark.parametrize("tool_name", ["move_file", "copy_file"])
def test_file_transfer_rejects_outside_paths_and_existing_destination_directories(tmp_path, tool_name):
    root = tmp_path / "temp"
    root.mkdir()
    (root / "directory").mkdir()
    (root / "source.txt").write_bytes(b"source")
    (tmp_path / "outside.txt").write_bytes(b"outside")
    transfer = getattr(BasicOps(root, "disable", None), tool_name)

    with pytest.raises(PermissionError):
        transfer("../outside.txt", "target.txt")

    with pytest.raises(PermissionError):
        transfer("source.txt", "../outside.txt", overwrite=True)

    with pytest.raises((OSError, ValueError)) as target_error:
        transfer("source.txt", "directory", overwrite=True)

    assert str(root).casefold() not in str(target_error.value).casefold()

    assert (tmp_path / "outside.txt").read_bytes() == b"outside"
    assert (root / "source.txt").read_bytes() == b"source"
    assert (root / "directory").is_dir()
    assert not (root / "target.txt").exists()


@pytest.mark.parametrize("tool_name", ["move_file", "copy_file"])
def test_directory_transfer_preserves_contents_and_requires_a_new_destination(tmp_path, tool_name):
    source = tmp_path / "drafts"
    (source / "empty").mkdir(parents=True)
    (source / "nested").mkdir()
    (source / "nested" / "notes.bin").write_bytes(b"\x00\xffnotes")
    taken = tmp_path / "taken"
    taken.mkdir()
    transfer = getattr(BasicOps(tmp_path, "disable", None), tool_name)

    with pytest.raises(ValueError):
        transfer("drafts", "drafts/inside/target")

    with pytest.raises(FileExistsError):
        transfer("drafts", "taken", overwrite=True)

    assert not (source / "inside").exists()
    assert not list(taken.iterdir())
    assert transfer("drafts", "archive/final", overwrite=True) == "archive/final"
    target = tmp_path / "archive" / "final"
    assert (target / "nested" / "notes.bin").read_bytes() == b"\x00\xffnotes"
    assert (target / "empty").is_dir()
    assert source.exists() == (tool_name == "copy_file")


def test_directory_copy_cleans_up_after_rejecting_a_nested_hard_link(tmp_path):
    root = tmp_path / "temp"
    source = root / "src"
    source.mkdir(parents=True)
    (source / "regular.txt").write_bytes(b"keep")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    os.link(outside, source / "link.txt")

    with pytest.raises(PermissionError):
        BasicOps(root, "disable", None).copy_file("src", "target")

    assert list(root.iterdir()) == [source]
    assert (source / "regular.txt").read_bytes() == b"keep"
    assert outside.read_bytes() == b"outside"


def test_edit_file_applies_multiple_hunks_to_the_numbered_lines(tmp_path):
    target = tmp_path / "draft.txt"
    target.write_bytes(b"title\r\nold\r\nmiddle\r\nlast\r\n")
    tools = BasicOps(tmp_path, "disable", None)
    patch = "@@ -1,2 +1,2 @@\n title\n-old\n+new\n@@ -4,0 +5 @@\n+added\n"

    assert tools.edit_file("draft.txt", patch) == "draft.txt"
    assert target.read_bytes() == b"title\r\nnew\r\nmiddle\r\nlast\r\nadded\r\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_edit_file_matches_read_file_first_line_and_preserves_the_bom(tmp_path, encoding):
    target = tmp_path / "draft.txt"
    target.write_bytes("旧内容\r\n".encode(encoding))
    tools = BasicOps(tmp_path, "disable", None)
    first_line, = tools.read_file(target.name)["lines"]
    patch = f"@@ -1 +1 @@\n-{first_line['text']}\n+新内容\n"

    assert tools.edit_file(target.name, patch) == target.name
    assert target.read_bytes() == "新内容\r\n".encode(encoding)
    assert tools.read_file(target.name)["lines"] == [{"line": 1, "text": "新内容"}]


def test_edit_file_leaves_the_file_unchanged_if_a_later_hunk_mismatches(tmp_path):
    target = tmp_path / "draft.txt"
    original = b"old\nother\nold\n"
    target.write_bytes(original)
    tools = BasicOps(tmp_path, "disable", None)
    patch = "@@ -1 +1 @@\n-old\n+new\n@@ -2 +2 @@\n-old\n+wrong\n"

    with pytest.raises(ValueError, match="第 2 行"):
        tools.edit_file("draft.txt", patch)

    assert target.read_bytes() == original


def test_edit_file_supports_unified_diff_without_final_newline(tmp_path):
    target = tmp_path / "draft.txt"
    target.write_bytes(b"start\nold")
    tools = BasicOps(tmp_path, "disable", None)
    patch = "@@ -2 +2 @@\n-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n"

    tools.edit_file("draft.txt", patch)
    assert target.read_bytes() == b"start\nnew"


def test_workspace_blocks_importing_an_external_file_through_links(tmp_path):
    root = tmp_path / "temp"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    tools = BasicOps(root, "disable", None)
    os.link(outside, root / "alias.txt")
    with pytest.raises(PermissionError):
        tools.read_file("alias.txt")

    with pytest.raises(PermissionError):
        asyncio.run(tools.add_cache_file("alias.txt"))

    for transfer in (tools.move_file, tools.copy_file):
        with pytest.raises(PermissionError):
            transfer("alias.txt", "target.txt")

    assert (root / "alias.txt").exists()
    assert not (root / "target.txt").exists()


def test_workspace_errors_show_only_relative_paths(tmp_path):
    workspace = Workspace(tmp_path)
    directory = workspace.root / "images"
    directory.mkdir()
    occupied = directory / "occupied.txt"
    occupied.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError) as exists:
        with workspace.write(occupied, overwrite=False):
            pass

    with pytest.raises(FileNotFoundError) as missing:
        with workspace.read(directory / "absent.txt"):
            pass

    with pytest.raises(FileNotFoundError) as missing_directory:
        with workspace.directory(workspace.root / "absent-dir"):
            pass

    with pytest.raises(FileNotFoundError) as missing_delete:
        workspace.delete_file(directory / "absent.txt")

    with pytest.raises(OSError) as replace_directory:
        with workspace.write(directory, overwrite=True) as stream:
            stream.write(b"replacement")

    with pytest.raises(IsADirectoryError) as root:
        workspace.delete_file(workspace.root)

    errors = (exists, missing, missing_directory, missing_delete, replace_directory, root)
    assert all(str(workspace.root).casefold() not in str(error.value).casefold() for error in errors)
    assert "occupied.txt" in str(exists.value)
    assert "absent.txt" in str(missing.value)
    assert "absent-dir" in str(missing_directory.value)
    assert "absent.txt" in str(missing_delete.value)
    assert replace_directory.value.errno is not None
    for name in (replace_directory.value.filename, replace_directory.value.filename2):
        if name is not None:
            assert not Path(name).is_absolute()

    assert occupied.read_text(encoding="utf-8") == "keep"


def test_workspace_hides_the_path_in_resolution_errors(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)

    def fail_to_resolve(path):
        raise RuntimeError(f"Symlink loop from {path}")

    monkeypatch.setattr(type(workspace.root), "resolve", fail_to_resolve)
    with pytest.raises(RuntimeError, match="broken") as failure:
        workspace.path("broken")

    assert str(workspace.root) not in str(failure.value)


def test_list_dir_returns_a_path_relative_to_the_workspace(tmp_path):
    target = tmp_path / "images" / "icons"
    target.mkdir(parents=True)
    tools = BasicOps(tmp_path, "disable", None)

    assert tools.list_dir()["path"] == "."
    assert tools.list_dir(str(target))["path"] == "images/icons"


def test_export_cache_file_copies_bytes_without_removing_the_cached_file(tmp_path, monkeypatch):
    from TIYA import file_cache

    workspace = tmp_path / "temp"
    workspace.mkdir()
    cache = file_cache.FileCache(tmp_path / "cache")
    monkeypatch.setattr(file_cache, "_DEFAULT_CACHE", cache)
    tools = BasicOps(workspace, "disable", None)
    payload = b"\x00\xffcached"
    try:
        hash_name = cache.add_file(payload)
        assert tools.export_cache_file(hash_name, "images/export.bin") == "images/export.bin"
        target = workspace / "images" / "export.bin"
        assert target.read_bytes() == payload

        target.write_bytes(b"keep")
        with pytest.raises(FileExistsError):
            tools.export_cache_file(hash_name, "images/export.bin")

        assert target.read_bytes() == b"keep"
        assert tools.export_cache_file(hash_name, "images/export.bin", overwrite=True) == "images/export.bin"
        assert target.read_bytes() == payload
        assert cache.get_file_path(hash_name).read_bytes() == payload
    finally:
        asyncio.run(cache.close())


def test_export_cache_file_rejects_missing_hash_and_outside_destination(tmp_path, monkeypatch):
    from TIYA import file_cache

    workspace = tmp_path / "temp"
    workspace.mkdir()
    cache_root = tmp_path / "cache"
    cache = file_cache.FileCache(cache_root)
    monkeypatch.setattr(file_cache, "_DEFAULT_CACHE", cache)
    tools = BasicOps(workspace, "disable", None)
    try:
        with pytest.raises(FileNotFoundError, match="file_cache") as missing:
            tools.export_cache_file("a" * 32, "nested/export.bin")

        assert str(cache_root).casefold() not in str(missing.value).casefold()
        assert not list(workspace.iterdir())

        hash_name = cache.add_file(b"cached")
        with pytest.raises(PermissionError):
            tools.export_cache_file(hash_name, "../outside.bin")

        assert not (tmp_path / "outside.bin").exists()
    finally:
        asyncio.run(cache.close())


@pytest.fixture
def image_cache(tmp_path, monkeypatch):
    from TIYA import file_cache

    cache = file_cache.FileCache(tmp_path / "cache")
    monkeypatch.setattr(file_cache, "_DEFAULT_CACHE", cache)
    yield cache
    asyncio.run(cache.close())


def test_read_image_validates_input_and_preserves_small_static_images(tmp_path, image_cache):
    root = tmp_path / "temp"
    root.mkdir()
    source = root / "image.png"
    Image.new("RGBA", (12, 8), (30, 60, 90, 120)).save(source)
    (root / "invalid.png").write_bytes(b"not a picture")
    Image.new("RGB", (4, 4)).save(tmp_path / "outside.png")
    tools = BasicOps(root, "disable", None)
    with pytest.raises(ValueError, match="path.*hash_name"):
        asyncio.run(tools.read_image())

    with pytest.raises(ValueError, match="有效图片"):
        asyncio.run(tools.read_image(path="invalid.png"))

    with pytest.raises(PermissionError):
        asyncio.run(tools.read_image(path="../outside.png"))

    content = source.read_bytes()
    hash_name = image_cache.add_file(content, "IMAGE")
    first = asyncio.run(tools.read_image(path="image.png"))
    second = asyncio.run(tools.read_image(hash_name=hash_name))

    batch, count = tools.peek_image_batch()
    assert count == 2
    assert [image.name for image in batch if isinstance(image, ImagePrompt)] == [
        first["reference_id"], second["reference_id"],
    ]
    assert all(image.hash_name == hash_name for image in batch if isinstance(image, ImagePrompt))
    assert source.read_bytes() == image_cache.get_file_path(hash_name).read_bytes()
    tools.confirm_image_batch(count)
    assert not tools.has_pending_images()


def test_read_image_compresses_and_sends_every_animation_frame_across_batches(tmp_path, image_cache, monkeypatch):
    monkeypatch.setattr(BasicOps, "_IMAGE_STATIC_LIMIT", 3500, raising=False)
    monkeypatch.setattr(BasicOps, "_IMAGE_BATCH_BYTES", 5000, raising=False)
    Image.effect_noise((180, 180), 80).save(tmp_path / "large.png")
    frames = [Image.new("RGB", (16, 16), (index * 20, 0, 0)) for index in range(12)]
    frames[0].save(tmp_path / "animation.gif", save_all=True, append_images=frames[1:], duration=40)
    tools = BasicOps(tmp_path, "disable", None)
    asyncio.run(tools.read_image(path="large.png"))
    batch, count = tools.peek_image_batch()
    assert count == 1
    (static,) = [item for item in batch if isinstance(item, ImagePrompt)]
    assert image_cache.get_file_path(static.hash_name).stat().st_size <= 3500
    tools.confirm_image_batch(count)

    result = asyncio.run(tools.read_image(path="animation.gif"))
    colors = []
    while tools.has_pending_images():
        batch, count = tools.peek_image_batch()
        assert 0 < count < 12
        sizes = []
        for item in batch:
            if isinstance(item, ImagePrompt):
                assert item.name == result["reference_id"]
                path = image_cache.get_file_path(item.hash_name)
                sizes.append(path.stat().st_size)
                with Image.open(path) as image:
                    colors.append(image.getpixel((0, 0))[0])

        assert sum(4 * ((size + 2) // 3) for size in sizes) <= 5000
        assert [item.text for item in batch if isinstance(item, TextPrompt)] == [
            f"已发送 {len(colors)} 帧，总共 12 帧",
        ]
        tools.confirm_image_batch(count)

    assert len(colors) == 12
    assert colors == sorted(colors)
    assert colors[0] == 0 and colors[-1] >= 215


def test_agent_retains_failed_image_batch_and_triggers_the_next_on_success(tmp_path, image_cache, monkeypatch):
    settings = SimpleNamespace(MaxReactTimes=20, NoteReactTimes=15, AgentWorkerTimeout=4)
    monkeypatch.setattr(agent_module, "SETTING_CFG", SimpleNamespace(Agent=settings))
    monkeypatch.setattr(BasicOps, "_IMAGE_BATCH_BYTES", 140, raising=False)
    for name, color in (("first.png", "red"), ("next.png", "blue")):
        Image.new("RGB", (4, 4), color).save(tmp_path / name)

    async def run():
        agent = object.__new__(BaseAgent)
        agent._initiated = True
        agent._initial_prompt_pending = False
        agent._run_queue = None
        agent._suspending = False
        agent._react_times = agent._retry_times = 0
        agent._basic_ops = BasicOps(tmp_path, "disable", None)
        agent._last_call_ids = {}
        agent._merge_calls = []
        agent._cb_merge_lock = asyncio.Lock()
        agent.control_retry_limit = 0
        agent.control_timeout = 1
        agent.control = SimpleNamespace(context=Context(SystemPrompt("system")))
        agent._logger = Mock()
        agent._history = Mock()
        agent._log_prefix = lambda: "test"
        agent._update_status = lambda: None
        agent._schedule_tool_event_delivery = Mock()
        agent.handle_response = AsyncMock()
        agent.event = asyncio.Event()
        agent.event.set()
        agent.suspend_event = asyncio.Event()
        agent.suspend_event.set()
        first = await agent._basic_ops.read_image(path="first.png")
        second = await agent._basic_ops.read_image(path="next.png")
        attempts = []
        continued = asyncio.Event()

        async def ask(prompts, **kwargs):
            image, = [item for item in prompts if isinstance(item, ImagePrompt)]
            progress, = [item.text for item in prompts if isinstance(item, TextPrompt)]
            attempts.append((image.name, progress))
            if len(attempts) == 1:
                return None
            if len(attempts) == 3:
                continued.set()
            return Prompts(TextPrompt("assistant", "received"))

        agent.control.ask = ask
        assert await agent.run(Prompts(), from_user=False) is None
        assert agent._basic_ops.has_pending_images()
        assert await agent.run(Prompts(), from_user=False) is not None
        await asyncio.wait_for(continued.wait(), 3)
        await agent.event.wait()
        assert attempts == [
            (first["reference_id"], "已发送 1 张，总共 2 张"),
            (first["reference_id"], "已发送 1 张，总共 2 张"),
            (second["reference_id"], "已发送 2 张，总共 2 张"),
        ]
        assert not agent._basic_ops.has_pending_images()

    asyncio.run(run())


def test_download_and_cache_use_workspace_paths(tmp_path, monkeypatch):
    from TIYA.agent_tools.basic_ops.tools import runtime

    root = tmp_path / "temp"
    root.mkdir()
    tools = BasicOps(root, "disable", None)
    calls = []

    async def cache(path):
        calls.append(path)
        return "demo.png"

    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"demo")))
    monkeypatch.setattr(runtime.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(runtime, "add_file_async", cache)
    result = tools.download_file("https://example.test/image.png", "images/demo.png")
    assert result["success"] is True
    assert result["message"]
    assert result["status_code"] == 200
    assert result["path"] == "images/demo.png"
    assert result["hash_name"] == ""
    assert result["size"] == 4
    assert (root / "images/demo.png").read_bytes() == b"demo"
    assert asyncio.run(tools.add_cache_file("images/demo.png")) == "demo.png"
    assert calls == [b"demo"]


def test_download_can_store_directly_in_the_shared_cache(tmp_path, monkeypatch):
    from TIYA.agent_tools.basic_ops.tools import runtime

    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"asset")))
    store = Mock(return_value="asset-hash")
    monkeypatch.setattr(runtime.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(runtime, "add_file", store, raising=False)

    result = BasicOps(tmp_path, "disable", None).download_file("https://example.test/asset", to_cache=True)

    assert result["success"] is True
    assert result["status_code"] == 200
    assert result["hash_name"] == "asset-hash"
    assert result["size"] == 5
    assert result["path"] == ""
    assert not list(tmp_path.iterdir())
    store.assert_called_once_with(b"asset")


@pytest.mark.parametrize(("status", "error_type"), [(404, ValueError), (None, RuntimeError)])
def test_download_failures_raise_with_status_without_overwriting_the_file(tmp_path, monkeypatch, status, error_type):
    from TIYA.agent_tools.basic_ops.tools import runtime

    def respond(request):
        if status is None:
            raise httpx.ConnectError("connection failed", request=request)

        return httpx.Response(status, content=b"not found")

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(runtime.httpx, "Client", lambda **_: client)
    existing = tmp_path / "keep.txt"
    existing.write_bytes(b"keep me")

    with pytest.raises(error_type) as raised:
        BasicOps(tmp_path, "disable", None).download_file(
            "https://example.test/asset", "keep.txt", overwrite=True,
        )

    result, = raised.value.args
    assert result["success"] is False
    assert result["message"]
    assert result["status_code"] == ("" if status is None else status)
    assert result["path"] == ""
    assert result["hash_name"] == ""
    assert result["size"] == ""
    assert existing.read_bytes() == b"keep me"
    assert list(tmp_path.iterdir()) == [existing]


@pytest.mark.parametrize("headers", [{"Content-Length": "5"}, {}])
def test_download_checks_declared_size_before_reading_and_actual_size_while_streaming(tmp_path, monkeypatch, headers):
    from TIYA.agent_tools.basic_ops.tools import runtime

    reads = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            reads.append(True)
            yield b"demo"
            yield b"x"

    client = httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, headers=headers, stream=Body()),
    ))
    monkeypatch.setattr(runtime.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(BasicOps, "_DOWNLOAD_LIMIT", 4)

    with pytest.raises(ValueError) as raised:
        BasicOps(tmp_path, "disable", None).download_file("https://example.test/asset", "asset")

    result, = raised.value.args
    assert result["status_code"] == 200
    assert "超过" in result["message"]
    assert reads == ([] if headers else [True])
    assert not list(tmp_path.iterdir())


def test_read_file_strips_only_the_initial_bom_and_preserves_utf8_at_the_byte_limit(tmp_path, monkeypatch):
    tools = BasicOps(tmp_path, "disable", None)
    (tmp_path / "encoded.txt").write_bytes("\ufeff中文\n\ufeff正文\n".encode("utf-8"))

    assert tools.read_file("encoded.txt")["lines"] == [
        {"line": 1, "text": "中文"},
        {"line": 2, "text": "\ufeff正文"},
    ]
    assert tools.read_file("encoded.txt", start_line=2)["lines"] == [{"line": 2, "text": "\ufeff正文"}]

    monkeypatch.setattr(BasicOps, "_READ_LIMIT", 4)
    result = tools.read_file("encoded.txt")
    assert result["lines"] == [{"line": 1, "text": "中"}]
    assert result["truncated"] is True


def test_read_file_reports_the_relative_path_and_line_of_invalid_utf8(tmp_path, monkeypatch):
    tools = BasicOps(tmp_path, "disable", None)
    (tmp_path / "encoded.txt").write_bytes(b"ok\n\xffabc\n")
    monkeypatch.setattr(BasicOps, "_READ_LIMIT", 2)

    with pytest.raises(ValueError, match=r"UTF-8.*encoded\.txt.*第 2 行") as raised:
        tools.read_file(str(tmp_path / "encoded.txt"), start_line=2)

    assert str(tmp_path) not in str(raised.value)


def test_docker_launch_mounts_only_current_temp(tmp_path):
    args = docker_argv("tiya-sandbox-test", tmp_path, "tiya:test")
    assert args[args.index("--mount") + 1] == f"type=bind,source={tmp_path},target=/workspace"
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--workdir") + 1] == "/"
    assert args[args.index("--user") + 1].split(":")[0] != _docker_shell_user().split(":")[0]
    assert "--privileged" not in args


def test_docker_shells_share_the_agent_sandbox_until_the_last_close(tmp_path, monkeypatch):
    from TIYA.agent_tools.basic_ops.tools import runtime

    async def scenario():
        first = SimpleNamespace(running=True, close=AsyncMock())
        second = SimpleNamespace(running=True, close=AsyncMock())
        third = SimpleNamespace(running=True, close=AsyncMock())
        start_sandbox = AsyncMock(side_effect=[first, second, third])
        monkeypatch.setattr(runtime._DockerSandbox, "start", start_sandbox)

        async def start_session(workspace, cwd, *args, released, container=None, **kwargs):
            if cwd.name == "broken":
                raise RuntimeError("docker exec failed")

            session = Mock(_container=container)

            async def close():
                await released(session)

            session.close = close
            return session

        monkeypatch.setattr(ShellSession, "_start", start_session)
        ops = BasicOps(tmp_path, "docker", None)
        (tmp_path / "broken").mkdir()
        one, two = await asyncio.gather(ops.open_shell(), ops.open_shell())
        assert one._container is two._container is first
        start_sandbox.assert_awaited_once_with(tmp_path.resolve())
        with pytest.raises(RuntimeError, match="docker exec failed"):
            await ops.open_shell("broken")

        await one.close()
        first.close.assert_not_awaited()
        await two.close()
        first.close.assert_awaited_once()

        with pytest.raises(RuntimeError, match="docker exec failed"):
            await ops.open_shell("broken")

        second.close.assert_awaited_once()
        reopened = await ops.open_shell()
        assert reopened._container is third
        await ops.close()
        third.close.assert_awaited_once()

    asyncio.run(scenario())


def test_shell_ttl_closes_a_busy_session_even_while_output_is_read(tmp_path):
    async def scenario():
        ops = BasicOps(tmp_path, "host", None)
        session = await ops.open_shell(ttl_seconds=1)
        loop = (
            "Write-Output 'ttl_loop_started'; while ($true) { Start-Sleep -Milliseconds 50 }"
            if os.name == "nt" else "echo ttl_loop_started; while true; do sleep 0.05; done"
        )
        try:
            await session.write_stdin(loop)
            output = await session.read_output(timeout_seconds=3)
            assert any(line["text"] == "ttl_loop_started" for line in output["lines"])

            async with asyncio.timeout(6):
                while session in ops._sessions:
                    await session.read_output(tail_lines=1)
                    await asyncio.sleep(0.05)

            output = await session.read_output(tail_lines=1)
            assert output["running"] is False
            assert output["returncode"] is not None
            with pytest.raises(RuntimeError, match="终端已关闭"):
                await session.write_stdin("echo should_not_run")
        finally:
            await ops.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("ttl_seconds", [0, -1, float("inf"), float("nan")])
def test_open_shell_rejects_invalid_ttl(tmp_path, ttl_seconds):
    ops = BasicOps(tmp_path, "disable", None)
    with pytest.raises(ValueError, match="ttl_seconds"):
        asyncio.run(ops.open_shell(ttl_seconds=ttl_seconds))


@pytest.mark.parametrize("mode", ["manual", "on_output", "interval"])
def test_shell_keeps_state_and_emits_numbered_output(tmp_path, mode):
    async def scenario():
        events = []
        rejected = []

        def enqueue(**event):
            if not rejected:
                rejected.append(event)
                return False

            events.append(event)
            return True

        session = await ShellSession._start(
            tmp_path, tmp_path, "host", mode, 0.05, 50, 10,
            enqueue, AsyncMock(), ttl_seconds=10,
        )
        try:
            with pytest.raises(ValueError, match=r"Ctrl\+C"):
                await session.write_stdin("\x03")

            first, second = ("$testValue = 'persistent'", "Write-Output $testValue") if os.name == "nt" else (
                "testValue=persistent", "printf '%s\\n' \"$testValue\"",
            )
            written = await session.write_stdin(first)
            assert written["reference_id"] == session.reference_id
            await session.write_stdin(second)
            cursor = 1
            async with asyncio.timeout(4):
                while True:
                    output = await session.read_output(from_line=cursor, timeout_seconds=1)
                    if any(entry["text"] == "persistent" for entry in output["lines"]):
                        break

                    cursor = output["next_cursor"]

            assert output["next_cursor"] == output["lines"][-1]["line"] + 1
            assert output["reference_id"] == session.reference_id
            assert UUID(session.reference_id).hex == session.reference_id
            if mode != "manual":
                async with asyncio.timeout(3):
                    while not events:
                        await asyncio.sleep(0.02)

                event = events[0]
                assert rejected == [event]
                assert event["coalesce_key"] == f"basic_ops:open_shell:{session.reference_id}"
                assert event["skill_name"] == "basic_ops"
                assert event["tool_name"] == "open_shell"
                assert "object_id" not in event
                assert event["content"]["reference_id"] == session.reference_id
                assert any(entry["text"] == "persistent" for entry in event["content"]["lines"])

                await session.write_stdin("echo next_output")
                async with asyncio.timeout(3):
                    while not any(line["text"] == "next_output" for item in events[1:]
                                  for line in item["content"]["lines"]):
                        await asyncio.sleep(0.02)

                assert all(item["coalesce_key"] == event["coalesce_key"] for item in events)
                assert all(line["line"] >= event["content"]["next_cursor"] for item in events[1:]
                           for line in item["content"]["lines"])

            tail = await session.read_output(tail_lines=1)
            assert len(tail["lines"]) == 1

        finally:
            closed = await session.close()

        assert closed["reference_id"] == session.reference_id
        assert session._process.returncode is not None

    asyncio.run(scenario())


def test_agent_owns_event_delivery_and_coalesces_content(monkeypatch):
    async def scenario():
        agent = object.__new__(BaseAgent)
        agent._tool_events = {}
        agent._tool_event_task = None
        agent._initiated = True
        agent.event = asyncio.Event()
        agent.suspend_event = asyncio.Event()
        agent.suspend_event.set()
        agent.control = SimpleNamespace()
        monkeypatch.setattr(agent, "_TOOL_EVENT_RETRY_DELAY", 0)
        seen = []
        sent_text = []
        sent = asyncio.Event()

        async def run(prompt, from_user):
            assert not from_user
            text = prompt.text.split("\n", 1)[1]
            sent_text.append(text)
            seen.append(json.loads(text))
            if len(seen) == 1:
                return None

            sent.set()
            return object()

        agent.run = run
        payload = {"line": 1}
        assert agent.enqueue_tool_event(skill_name="demo", tool_name="open",
                                        coalesce_key="stream", content=payload)
        payload["line"] = 99
        assert agent.enqueue_tool_event(skill_name="other", tool_name="later",
                                        coalesce_key="stream", content={"line": 2})
        assert agent.enqueue_tool_event(skill_name="assets", tool_name="make", content="demo.png")
        assert agent._tool_event_task is None
        with pytest.raises(TypeError):
            agent.enqueue_tool_event(skill_name="demo", tool_name="open", coalesce_key=5, content=None)

        agent.event.set()
        await agent.after_run(None)
        first_check = agent._tool_event_task
        assert first_check is not None

        async def user_turn():
            agent.event.clear()
            assert agent.enqueue_tool_event(skill_name="demo", tool_name="open", coalesce_key="stream",
                                            content={"line": 3})
            await first_check
            assert not seen
            agent.event.set()
            await agent.after_run(None)

        try:
            await asyncio.wait_for(asyncio.create_task(user_turn()), 2)
            await asyncio.wait_for(sent.wait(), 2)
            assert agent._tool_event_task is None
            merged, separate = seen[0]
            assert seen[1] == seen[0]
            assert sent_text[0] == sent_text[1] == json.dumps(seen[0], ensure_ascii=False, indent=2)
            assert merged == {"skill_name": "demo", "tool_name": "open",
                              "coalesce_key": "stream", "content": [{"line": 1}, {"line": 2}, {"line": 3}]}
            assert separate["content"] == ["demo.png"]
            assert UUID(separate["coalesce_key"]).hex == separate["coalesce_key"]
            sent.clear()
            assert agent.enqueue_tool_event(content=None)
            await asyncio.wait_for(sent.wait(), 2)
            assert seen[2][0]["content"] == [None]
            assert seen[2][0]["skill_name"] == "未指定SKILL"
            assert seen[2][0]["tool_name"] == "未指定TOOL"
        finally:
            agent._initiated = False
            if agent._tool_event_task is not None:
                agent._tool_event_task.cancel()
                await asyncio.gather(agent._tool_event_task, return_exceptions=True)

    asyncio.run(scenario())


def test_agent_tool_event_rejects_invalid_or_oversized_content_before_enqueuing(monkeypatch):
    agent = object.__new__(BaseAgent)
    agent._tool_events = {}
    agent._initiated = True
    agent.event = asyncio.Event()
    source = {"skill_name": "demo", "tool_name": "open", "coalesce_key": "key"}
    event = {**source, "content": ["中文"]}
    event_bytes = len(json.dumps(event, ensure_ascii=False).encode("utf-8"))
    monkeypatch.setattr(agent, "_TOOL_EVENT_BYTES", event_bytes)

    assert agent.enqueue_tool_event(**source, content="中文")
    assert not agent.enqueue_tool_event(**source, content="more")
    assert agent.enqueue_tool_event(**{**source, "coalesce_key": "new"}, content="中文")
    with pytest.raises(ValueError, match="16 KiB"):
        agent.enqueue_tool_event(**{**source, "coalesce_key": "big"}, content="中文 too large")

    with pytest.raises(ValueError):
        agent.enqueue_tool_event(**source, content=float("nan"))

    with pytest.raises(TypeError):
        agent.enqueue_tool_event(**source, content=object())


@pytest.mark.parametrize("enabled", [False, True])
def test_basic_ops_registers_directly_and_protects_the_packaged_skill(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(object_tools, "SETTING_CFG", SimpleNamespace(Agent=SimpleNamespace(DefaultHookObjectTTL=3600)))
    discover = Mock(side_effect=AssertionError("built-ins use explicit registration"))
    monkeypatch.setattr(SkillManager, "_getmember_from_python_package", discover)
    monkeypatch.setattr("TIYA.agent.agent_skill.shutil.move", Mock(side_effect=AssertionError("unexpected directory move")))
    agent = object.__new__(BaseAgent)
    agent._functions = {}
    agent._functions_name_mapping = {}
    agent._functions_source_mapping = {}
    agent._skills = SkillManager(tmp_path, "default", agent.register_function, lambda _: None)
    events = []

    def enqueue(**event):
        events.append(event)
        return True

    manager_objects = agent._skills.OBJECT_TOOL
    ops = BasicOps(agent._skills.temp_dir, "host" if enabled else "disable", enqueue)
    agent._basic_ops = ops
    from TIYA.agent_tools.basic_ops.tools import runtime

    source = Path(runtime.__file__).parents[1]
    agent._skills.initiate()
    for name in ("basic_ops", "skill_installer", "websearch"):
        assert agent._skills.skills[name].root == source.parent / name

    settings = agent._skills.tools_default_setting
    assert settings["basic_ops"]["read_image"] == {"wait": False, "callback": "CALL"}
    assert settings["basic_ops"]["ShellSession.read_output"] == {"wait": False, "callback": "CALL"}
    assert settings["skill_installer"]["install_skill"] == {"wait": True, "callback": "CALL"}
    assert settings["websearch"]["search"] == {"wait": False, "callback": "ALWAYS"}

    settings["basic_ops"]["ShellSession.read_output"] = {"callback": "EXCEPTION"}
    agent._load_basic_ops()
    skill = agent._skills.skills["basic_ops"]
    assert skill.root == source
    assert skill.version == "0.1.0"
    assert skill.classes[ShellSession].settings["read_output"] == {"callback": "EXCEPTION"}
    assert "open_shell" in skill.tools
    shell_schema = agent.load_external_tool("basic_ops", "open_shell")
    assert shell_schema["returns"] == {"type": "string"}
    assert shell_schema["parameters"]["properties"]["ttl_seconds"]["default"] == 900
    assert skill.tools["list_dir"] == ops.list_dir
    rg_schema = agent.load_external_tool("basic_ops", "rg")
    assert rg_schema["parameters"]["required"] == ["args"]
    assert skill.tools["rg"] == ops.rg
    delete_parameters = agent.load_external_tool("basic_ops", "delete_file")["parameters"]
    assert delete_parameters["required"] == ["path"]
    assert delete_parameters["properties"]["directory_mode"]["type"] == "boolean"
    for name in ("move_file", "copy_file", "export_cache_file"):
        assert agent.load_external_tool("basic_ops", name)["returns"] == {"type": "string"}
        assert skill.tools[name] == getattr(ops, name)

    assert "基础操作" in agent._skills.load_skill("basic_ops")["basic_ops"]
    assert agent._skills.tools_default_setting["basic_ops"]["list_dir"] == {"wait": False, "callback": "CALL"}
    with pytest.raises(PermissionError):
        agent._skills.uninstall_skill("basic_ops")

    assert (source / "SKILL.md").is_file()
    discover.assert_not_called()
    async def scenario():
        if not enabled:
            with pytest.raises(PermissionError):
                await skill.tools["open_shell"]()

            ops.terminal_mode = "host"

        object_id = await skill.tools["open_shell"](output_mode="on_output")
        proxy = manager_objects._get_object_proxy(object_id)
        try:
            session = proxy.object
            assert type(session) is ShellSession
            assert manager_objects.get_object_method_schema(object_id, "read_output")["schema"]["name"] == "read_output"
            written = await session.write_stdin("echo registered")
            async with asyncio.timeout(4):
                while not any(entry["text"] == "registered" for event in events for entry in event["content"]["lines"]):
                    await asyncio.sleep(0.02)

            assert all(event["content"]["reference_id"] == written["reference_id"] for event in events)
            ops.terminal_mode = "disable"
            with pytest.raises(PermissionError):
                await session.write_stdin("echo disabled")

            await manager_objects.kill_object(object_id)
            assert session._process.returncode is not None

        finally:
            await ops.close()

    asyncio.run(scenario())


def test_shell_can_run_through_existing_agent_tasks(tmp_path, monkeypatch):
    settings = SimpleNamespace(Agent=SimpleNamespace(
        AgentWorkerTimeout=8, AgentTaskRetryLimit=1, DefaultHookObjectTTL=3600,
    ))
    for module in (agent_module, agent_runtime, object_tools):
        monkeypatch.setattr(module, "SETTING_CFG", settings)

    async def scenario():
        agent = object.__new__(BaseAgent)
        agent._functions = {}
        agent._functions_name_mapping = {}
        agent._functions_source_mapping = {}
        agent._last_call_ids = {}
        agent._history = Mock()
        agent._task_queue = AgentTaskQueue(max_accomplished_task=100)
        agent._schedule_tasks = SimpleNamespace(tasks={})
        agent.task_runner = SimpleNamespace(adjust_worker=AsyncMock())
        agent.save_agent_async = AsyncMock()
        agent.functions_default_setting = {
            name: {"wait": True, "callback": "EXCEPTION"}
            for name in ("run_external_tool", "object_method_executor")
        }
        agent.tools = {}
        agent._load_internal_tools()
        agent._skills = SkillManager(tmp_path, "default", agent.register_function, lambda _: None)
        agent._tool_events = {}
        agent._tool_event_task = None
        agent._initiated = True
        agent.event = asyncio.Event()
        agent.event.set()
        agent.suspend_event = asyncio.Event()
        agent.suspend_event.set()
        received = asyncio.Event()
        delivered = []

        async def receive(prompt, from_user):
            delivered.extend(json.loads(prompt.text.split("\n", 1)[1]))
            if any(line["text"] == "agent_worker" for event in delivered
                   for content in event["content"] for line in content["lines"]):
                received.set()
            return object()

        agent.run = receive
        root = tmp_path / "temp"
        ops = BasicOps(root, "host", agent.enqueue_tool_event)
        agent._basic_ops = ops
        agent._skills.initiate()
        agent._load_basic_ops()
        host = SimpleNamespace(manager=agent._task_queue, callback=AsyncMock(), pause_event=asyncio.Event(),
                               task_mapping={}, workers=[])
        host.pause_event.set()
        worker = Worker(host)
        host.workers.append(worker)

        async def call(function, call_id, arguments):
            await agent.handle_response(Prompts(ToolCall(function, call_id, arguments)))
            child = agent._get_task_lookup()[agent._last_call_ids[call_id]]
            await child.event.wait()
            assert child.status is TaskStatus.DONE, child.exceptions
            return child.results["result"]

        try:
            object_id = await call("run_external_tool", "open", {
                "source_name": "basic_ops", "tool_name": "open_shell",
                "arguments": {"output_mode": "on_output", "ttl_seconds": 30},
            })
            assert isinstance(object_id, str)
            shell = await call("object_method_executor", "shell-type", {
                "object_id": object_id, "method_name": "get_shell_type", "arguments": {},
            })
            assert shell["object_id"] == object_id
            assert shell["result"] == ("powershell" if os.name == "nt" else "bash")
            result = await call("object_method_executor", "write", {
                "object_id": object_id, "method_name": "write_stdin", "arguments": {"text": "echo agent_worker"},
            })
            assert result["object_id"] == object_id
            assert result["result"]["bytes_written"] > 0
            reference_id = result["result"]["reference_id"]
            await received.wait()
            assert all(content["reference_id"] == reference_id
                       for event in delivered for content in event["content"])
            assert any(line["text"] == "agent_worker" and line["line"] > 0
                       for event in delivered for content in event["content"] for line in content["lines"])
            for method_name in ("read_output", "close"):
                result = await call("object_method_executor", method_name, {
                    "object_id": object_id, "method_name": method_name, "arguments": {},
                })
                assert result["object_id"] == object_id
                assert result["result"]["reference_id"] == reference_id

        finally:
            agent._initiated = False
            if agent._tool_event_task is not None:
                agent._tool_event_task.cancel()
                await asyncio.gather(agent._tool_event_task, return_exceptions=True)
            await worker.kill(join=False)
            await worker.running_loop
            await ops.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=12))


def test_group_agent_receives_terminal_mode_at_startup_and_on_config_reload(monkeypatch, tmp_path):
    settings = {"terminal_enabled": True, "terminal_sandbox": False}
    monkeypatch.setattr(group_chat, "GROUPS_CFG", {"Groups": {"demo": settings}})
    observer = ConfigObserver()
    monkeypatch.setattr(group_chat, "CONFIG_OBSERVER", observer)

    def init_base(agent, *, host_id, terminal_mode="disable", **_):
        agent.display_uid = host_id
        agent._basic_ops = BasicOps(tmp_path, terminal_mode, None)
        agent.functions_default_setting = {}

    monkeypatch.setattr(BaseAgent, "__init__", init_base)
    host = Mock(group_id="demo", data_path=tmp_path)
    agent = group_chat.GroupChatAgent(host=host)
    assert agent._basic_ops.terminal_mode == "host"
    settings["terminal_sandbox"] = True
    observer.update()
    assert agent._basic_ops.terminal_mode == "docker"
    settings["terminal_enabled"] = False
    observer.update()
    assert agent._basic_ops.terminal_mode == "disable"
