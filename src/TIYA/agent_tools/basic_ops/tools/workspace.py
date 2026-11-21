from __future__ import annotations

import os
import shutil
import stat
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, Iterator
from uuid import uuid4


class Workspace:
    """TEMP 文件访问。打开的目录在操作期间充当路径边界。"""

    def __init__(self, root: Path):
        self.root = root.absolute()
        self.root = self._resolve(self.root)

    def _display_path(self, path: Path) -> str:
        if not path.is_absolute():
            return path.as_posix()
        if path.is_relative_to(self.root):
            return path.relative_to(self.root).as_posix()

        return "工作区外路径"

    @contextmanager
    def _relative_file_errors(self, path: Path) -> Iterator[None]:
        """保留系统错误码，用相对路径替换原生异常里的文件名。"""
        try:
            yield

        except OSError as exc:
            names = (exc.filename, exc.filename2)
            visible = tuple(
                self._display_path(Path(os.fsdecode(name))) if isinstance(name, (str, bytes, os.PathLike)) else name
                for name in names
            )
            if visible == names:
                raise

            raise type(exc)(exc.errno, exc.strerror, visible[0], getattr(exc, "winerror", None), visible[1]) from None

        except Exception as exc:
            if os.name == "nt":
                import pywintypes

                if isinstance(exc, pywintypes.error):
                    raise OSError(None, exc.strerror, self._display_path(path), exc.winerror) from None

            raise

    def _resolve(self, path: Path) -> Path:
        with self._relative_file_errors(path):
            try:
                return path.resolve()
            except RuntimeError:
                raise RuntimeError(f"无法解析工作区路径：{self._display_path(path)}") from None

    def path(self, name: str) -> Path:
        path = Path(os.path.abspath(self.root / name))
        if not path.is_relative_to(self.root):
            raise PermissionError("路径超出当前 Agent 的 TEMP 工作区")

        if os.name == "nt" and any(
            Path(part).is_reserved() or ":" in part or part.endswith((" ", "."))
            for part in path.relative_to(self.root).parts
        ):
            raise PermissionError("当前工作区不允许设备路径或备用数据流")

        if not self._resolve(path).is_relative_to(self.root):
            raise PermissionError("路径超出当前 Agent 的 TEMP 工作区")

        return path

    def _windows_open(self, path: Path, *, directory: bool):
        import win32con
        import win32file

        flags = win32file.FILE_FLAG_OPEN_REPARSE_POINT
        if directory:
            flags |= win32file.FILE_FLAG_BACKUP_SEMANTICS

        # 目录不共享 DELETE，以免在使用完整路径期间被换成联接。
        with self._relative_file_errors(path):
            handle = win32file.CreateFile(
                str(path), 0 if directory else win32con.GENERIC_READ,
                win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
                None, win32con.OPEN_EXISTING, flags, None,
            )

            try:
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise PermissionError("工作区文件工具不跟随链接或目录联接")
                if bool(attributes & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
                    raise ValueError(f"文件类型不匹配：{self._display_path(path)}")

            except BaseException:
                handle.Close()
                raise

        return handle

    @contextmanager
    def directory(self, path: Path, *, create: bool = False) -> Iterator[int | None]:
        if not path.is_relative_to(self.root):
            raise PermissionError("路径超出当前 Agent 的 TEMP 工作区")

        parts = path.relative_to(self.root).parts
        with self._relative_file_errors(path), ExitStack() as opened:
            if os.name == "nt":
                current = self.root
                opened.callback(self._windows_open(current, directory=True).Close)
                for part in parts:
                    current /= part
                    if create:
                        current.mkdir(exist_ok=True)

                    opened.callback(self._windows_open(current, directory=True).Close)

                yield None

            else:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                fd = os.open(self.root, flags)
                opened.callback(os.close, fd)
                for part in parts:
                    if create:
                        try:
                            os.mkdir(part, dir_fd=fd)
                        except FileExistsError:
                            pass

                    fd = os.open(part, flags, dir_fd=fd)
                    opened.callback(os.close, fd)

                yield fd

    @contextmanager
    def read(self, path: Path) -> Iterator[BinaryIO]:
        if path == self.root:
            raise IsADirectoryError(self._display_path(path))

        with self.directory(path.parent) as parent:
            if parent is None:
                import msvcrt
                import win32file

                handle = self._windows_open(path, directory=False)
                raw = handle.Detach()
                try:
                    fd = msvcrt.open_osfhandle(raw, os.O_RDONLY | os.O_BINARY)
                except OSError:
                    win32file.CloseHandle(raw)
                    raise

            else:
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)

            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                    raise PermissionError("工作区只允许读取普通文件，且不接受硬链接")

                yield stream

    @staticmethod
    def _is_reparse_point(info: os.stat_result) -> bool:
        return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)

    def _check_write_target(self, path: Path, parent: int | None, overwrite: bool, *, regular_only: bool) -> None:
        if overwrite and not regular_only:
            return

        name = path.name if parent is not None else str(path)
        try:
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return

        if not overwrite:
            raise FileExistsError(self._display_path(path))

        if not stat.S_ISREG(info.st_mode) or self._is_reparse_point(info):
            raise ValueError(f"只允许覆盖普通文件：{self._display_path(path)}")

    @contextmanager
    def write(self, path: Path, overwrite: bool, *, regular_only: bool = False) -> Iterator[BinaryIO]:
        if path == self.root:
            raise IsADirectoryError(self._display_path(path))

        with self.directory(path.parent, create=True) as parent:
            name = path.name if parent is not None else str(path)
            self._check_write_target(path, parent, overwrite, regular_only=regular_only)

            temporary = f".tiya-{uuid4().hex}.tmp"
            temp_name = temporary if parent is not None else str(path.parent / temporary)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            fd = os.open(temp_name, flags, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    yield stream

                if overwrite:
                    os.replace(temp_name, name, src_dir_fd=parent, dst_dir_fd=parent)
                else:
                    os.link(temp_name, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)

            finally:
                try:
                    os.unlink(temp_name, dir_fd=parent)
                except FileNotFoundError:
                    pass

    def _delete_windows_directory(self, path: Path) -> None:
        # 遍历期间锁住当前目录，避免它被替换成指向工作区外的联接。
        with self.directory(path), os.scandir(path) as entries:
            for entry in entries:
                child = path / entry.name
                info = entry.stat(follow_symlinks=False)
                if info.st_file_attributes & stat.FILE_ATTRIBUTE_DIRECTORY:
                    if self._is_reparse_point(info):
                        child.rmdir()
                    else:
                        self._delete_windows_directory(child)
                else:
                    child.unlink()

        path.rmdir()

    def delete_file(self, path: Path, directory_mode: bool = False) -> None:
        if path == self.root:
            raise IsADirectoryError(self._display_path(path))

        with self.directory(path.parent) as parent:
            name = path.name if parent is not None else str(path)
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if self._is_reparse_point(info):
                raise PermissionError("工作区文件工具不跟随链接或目录联接")

            if stat.S_ISDIR(info.st_mode):
                if directory_mode is not True:
                    raise IsADirectoryError(f"删除目录需要显式传入 directory_mode=True：{self._display_path(path)}")

                if parent is None:
                    self._delete_windows_directory(path)
                else:
                    shutil.rmtree(name, dir_fd=parent)

                return

            if not stat.S_ISREG(info.st_mode):
                raise ValueError("只允许删除普通文件或目录")

            os.unlink(name, dir_fd=parent)

    @contextmanager
    def _transfer_source(self, source: Path, target: Path) -> Iterator[tuple[int | None, os.stat_result]]:
        if source == self.root or target == self.root or source == target:
            raise ValueError("源和目标必须是不同的工作区文件或目录")

        with self.directory(source.parent) as parent:
            name = source.name if parent is not None else str(source)
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            is_directory = stat.S_ISDIR(info.st_mode)
            if self._is_reparse_point(info) or not (stat.S_ISREG(info.st_mode) or is_directory):
                raise ValueError(f"只允许操作普通文件或目录：{self._display_path(source)}")

            if not is_directory and info.st_nlink > 1:
                raise PermissionError(f"工作区文件工具不接受硬链接：{self._display_path(source)}")

            if is_directory and self._resolve(target).is_relative_to(self._resolve(source)):
                raise ValueError("目标不能位于源目录内")

            yield parent, info

    @staticmethod
    def _rename_new_directory(
        source: str,
        target: str,
        source_parent: int | None,
        target_parent: int | None,
    ) -> None:
        if target_parent is None:
            os.rename(source, target)
            return

        # POSIX rename 可以覆盖空目录，先独占创建目标名称。
        os.mkdir(target, dir_fd=target_parent)
        try:
            os.rename(source, target, src_dir_fd=source_parent, dst_dir_fd=target_parent)
        except OSError:
            with suppress(OSError):
                os.rmdir(target, dir_fd=target_parent)

            raise

    def move_file(self, source: Path, target: Path, overwrite: bool) -> None:
        with (
            self._transfer_source(source, target) as (source_parent, info),
            self.directory(target.parent, create=True) as target_parent,
        ):
            source_name = source.name if source_parent is not None else str(source)
            target_name = target.name if target_parent is not None else str(target)
            if stat.S_ISDIR(info.st_mode):
                self._check_write_target(target, target_parent, overwrite=False, regular_only=False)
                self._rename_new_directory(source_name, target_name, source_parent, target_parent)
                return

            self._check_write_target(target, target_parent, overwrite, regular_only=True)
            if overwrite:
                os.replace(source_name, target_name, src_dir_fd=source_parent, dst_dir_fd=target_parent)
            elif target_parent is None:
                os.rename(source_name, target_name)
            else:
                # 用 link 独占目标名称，避免 POSIX rename 默认覆盖文件。
                os.link(
                    source_name, target_name, src_dir_fd=source_parent, dst_dir_fd=target_parent, follow_symlinks=False,
                )
                try:
                    os.unlink(source_name, dir_fd=source_parent)
                except FileNotFoundError:
                    pass
                except OSError:
                    with suppress(FileNotFoundError):
                        current = os.stat(target_name, dir_fd=target_parent, follow_symlinks=False)
                        if os.path.samestat(info, current):
                            os.unlink(target_name, dir_fd=target_parent)

                    raise

    def _copy_regular_file(self, source: Path, target: Path, overwrite: bool = False) -> None:
        with self.read(source) as reader, self.write(target, overwrite, regular_only=True) as writer:
            shutil.copyfileobj(reader, writer)

    def _copy_directory(self, source: Path, target: Path) -> None:
        with (
            self.directory(source) as parent,
            os.scandir(source if parent is None else parent) as entries,
        ):
            for entry in entries:
                item = source / entry.name
                destination = target / entry.name
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or self._is_reparse_point(info):
                    raise PermissionError(f"工作区文件工具不跟随链接或目录联接：{self._display_path(item)}")

                if stat.S_ISDIR(info.st_mode):
                    with self.directory(destination, create=True):
                        self._copy_directory(item, destination)
                else:
                    self._copy_regular_file(item, destination)

    def copy_file(self, source: Path, target: Path, overwrite: bool) -> None:
        with self._transfer_source(source, target) as (_, info):
            if not stat.S_ISDIR(info.st_mode):
                self._copy_regular_file(source, target, overwrite)
                return

            with self.directory(target.parent, create=True) as parent:
                self._check_write_target(target, parent, overwrite=False, regular_only=False)
                target_name = target.name if parent is not None else str(target)
                # 复制完成后才发布目标目录，失败时只清理自己的临时目录。
                staging = target.with_name(f".tiya-{uuid4().hex}.tmp")
                staging_name = staging.name if parent is not None else str(staging)
                os.mkdir(staging_name, 0o700, dir_fd=parent)
                try:
                    self._copy_directory(source, staging)
                    self._rename_new_directory(staging_name, target_name, parent, parent)
                except BaseException:
                    with suppress(FileNotFoundError):
                        shutil.rmtree(staging_name, dir_fd=parent)

                    raise
