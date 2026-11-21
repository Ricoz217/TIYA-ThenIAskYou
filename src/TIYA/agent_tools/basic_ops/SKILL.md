---
name: basic_ops
description: >-
  操作当前 Agent 的 TEMP 工作区和共享文件缓存。用于列目录、读写和编辑文件、移动或复制文件、下载资源、查看图片，以及在启用终端时运行命令并读取输出。
compatibility: 在 TIYA 中使用。终端能力取决于当前 Agent 的配置。
metadata:
  version: "0.1.0"
---

# 基础操作

## 调用步骤

1. 先调用 `load_external_tool`，传入 `source_name="basic_ops"` 和所需的 `tool_name`，取得参数格式。
2. 用 `run_external_tool` 调用同一个工具，把参数放进 `arguments`。收到创建任务的回执时，从后续工具结果取得路径、句柄或其他返回值。
3. 文件工具的相对路径以当前 Agent 的 TEMP 工作区为基准。用 `.` 表示工作区根目录，用 `images/example.png` 这样的相对路径指定文件。

## 工作区文件

| 要做的事 | 工具与用法 |
| --- | --- |
| 查看目录 | `list_dir`，可用 `limit` 限制返回条目数。 |
| 阅读文本 | `read_file`，用 `start_line` 和 `max_lines` 分段读取 UTF-8 文本。行号从 1 开始，单次最多返回 16 KiB 文本。 |
| 写入完整文本 | `write_file`，传 `path` 和完整 `content`。覆盖已有文件时显式传 `overwrite=true`。 |
| 修改现有文本 | `edit_file`，先用 `read_file` 核对原文，再用 unified diff 描述局部修改。 |
| 移动、改名或复制 | `move_file` 或 `copy_file`，`target` 填完整的目标路径。两者支持目录，目录目标必须不存在。覆盖已有普通文件需要 `overwrite=true`。 |
| 删除 | `delete_file`。递归删除目录需要 `directory_mode=true`，TEMP 根目录受保护。 |

### 局部编辑示例

下面的 `run_external_tool` 调用把 `notes.txt` 第 2 行的 `待确认` 改为 `已确认`。

```json
{
  "source_name": "basic_ops",
  "tool_name": "edit_file",
  "arguments": {"path": "notes.txt", "patch": "@@ -2 +2 @@\n-待确认\n+已确认"}
}
```

`patch` 从 `@@` 段头开始。旧行和上下文全部匹配后才会写入。匹配失败时重新读取相关行，再生成补丁。

## 下载与共享文件缓存

- 用 `download_file` 下载已知的 HTTP(S) 文件直链，单个文件最多 64 MiB。保存到 TEMP 时传 `path`。直接存入共享缓存时传 `to_cache=true`，从成功结果中取 `hash_name`。先检查 `success`，失败时按 `message` 和 `status_code` 判断原因。
- 用 `add_cache_file(path)` 把工作区文件复制进共享缓存，取得 `hash_name`。需要引用缓存文件时保留这个值。
- 用 `export_cache_file(hash_name, path)` 把缓存文件复制到工作区。`path` 包含目标文件名，缓存原件会保留。覆盖已有普通文件时显式传 `overwrite=true`。

## 查看图片

调用 `read_image`，用 `path` 读取工作区图片，或用 `hash_name` 读取缓存图片，二者选一。记录返回的 `reference_id`，在后续上下文中按同一标识找到图片。静态图单张上限为 32 MiB，动图保留全部播放帧。每轮新增图片按 Base64 大小最多发送 48 MiB，分批时按累计进度识别已收到的图片或帧。

## 使用持久终端

### 何时使用终端

列目录、读写、编辑、移动、复制和删除文件时，优先使用对应的文件工具。需要运行程序、执行管道或使用系统命令时，再开启终端。

宿主终端按 TIYA 运行账户的权限执行，命令可以访问该账户有权访问的工作区外文件。Docker 终端中的 `/workspace` 是当前 Agent 的 TEMP 的可写挂载，容器里对它的更改和删除会直接影响工作区。

### 如何填写路径

- **文件工具和 `open_shell.cwd`** 以 TEMP 工作区为基准。`cwd="."` 从 TEMP 根目录启动，`cwd="notes"` 从已存在的 `notes` 子目录启动。
- **`write_stdin` 里的命令** 由 Shell 解释路径。`.` 和 `./` 指 Shell 当时所在的目录。执行 `cd` 或 `Set-Location` 后，后续相对路径会从新位置解析。
- **先确认当前目录。** Bash 用 `pwd`，PowerShell 用 `Get-Location`。确认位于 TEMP 根目录后，Bash 中可用 `'./images/example.png'`，PowerShell 中可用 `'.\images\example.png'`。Docker 中也可直接用 `'/workspace/images/example.png'`。位于其他目录时，使用已核对的完整绝对路径。
- **删除或覆盖前核对目标。** 先用只读命令确认实际路径，再指定完整的文件名或子目录名。PowerShell 处理具体路径时用 `-LiteralPath`，路径含空格时加引号。禁止把 `.`、`./`、`..`、`/workspace`、`/`、`\` 或盘符根目录（如 `C:\`）作为递归删除目标，也不要用通配符代替待删除的目标。路径未确认时，改用文件工具核对。

### 会话操作

1. 用 `open_shell` 创建终端并取得 `object_id`。`cwd` 相对于 TEMP，默认在根目录。终端可用性由当前 Agent 配置决定。
2. 用 `object_method_executor` 调用该对象的 `write_stdin`。传 `arguments={"text": "echo ready"}` 时，工具会默认追加换行。写入结果只确认输入已写入，命令输出另行读取。
3. 用 `read_output` 获取带行号的输出。`tail_lines=20` 读取最近 20 行。继续读取时，把 `next_cursor` 传给 `from_line`，可用 `timeout_seconds` 等待新输出，最长 30 秒。`gap=true` 表示起始位置早于缓冲区保留范围。
4. 用完后对同一个 `object_id` 调用 `close`。

短命令可以用默认的 `manual` 模式主动读取。需要自动获取输出时，在创建终端时选 `on_output`，或用 `interval` 配合 `interval_seconds` 定期检查。自动事件的 `content.type` 为 `shell_output`，用 `reference_id` 将事件与会话关联，用 `object_id` 执行对象方法。

终端就绪后默认存活 900 秒。长任务可以在开启时指定 `ttl_seconds`，读写期间照常计时，连续空闲 15 分钟也会关闭会话。`read_output` 的 `running` 表示 Shell 是否仍在运行，判断某条命令是否结束时应检查该命令的输出。

