---
name: basic_ops
description: 提供 Agent 对文件的基础操作能力，包括下载文件与 SHELL。在整个 Agent 运行过程中按需使用。
compatibility: 在 TIYA 中使用。终端能力取决于当前 Agent 的配置。
metadata:
  version: "0.1.0"
---

# 基础操作

## 使用方法

1. 先调用 `load_external_tool`，传入 `source_name="basic_ops"` 和所需的 `tool_name`，取得参数格式。
2. 用 `run_external_tool` 调用同一个工具，把参数放进 `arguments`。收到创建任务的回执后，从后续工具结果取返回值。
3. 每个 Agent 会分配一个独立工作区，文件工具以 `.` 表示工作区根目录。


## 文件工具

| 目标         | 工具与用法                                                                                                      |
|------------|------------------------------------------------------------------------------------------------------------|
| 查看目录       | `list_dir`，可用 `limit` 限制条目数。返回目录的相对 `path`，`entries` 每项含 `name` 和 `kind`（`file`、`directory` 或 `other`）。 |
| 查找文件或文本   | `rg`，用 `args=["--files", "-g", "*.png"]` 查文件名，用 `args=["-nF", "关键词"]` 查文本。范围填 `path`，结果见 `stdout`，错误见 `stderr`。未截断时 `exit_code=1` 表示无匹配。 |
| 阅读文本       | `read_file`，用 `start_line` 和 `max_lines` 分段读取 UTF-8 文本，每次最多 16 KiB。返回相对 `path`，`lines` 每项含行号 `line`（从 1 开始）和正文 `text`。 |
| 写入完整文本     | `write_file`，传 `path` 和完整 `content`。覆盖已有文件时显式传 `overwrite=true`。                                           |
| 修改现有文本     | `edit_file`，先用 `read_file` 核对原文，再用 unified diff 描述局部修改。                                                    |
| 移动、改名或复制   | `move_file` 或 `copy_file`，`target` 填完整的目标路径。两者支持目录，目录目标必须不存在。覆盖已有普通文件需要 `overwrite=true`。                  |
| 删除         | `delete_file`。递归删除目录需要 `directory_mode=true`，工作区根目录受保护。                                                    |
| 共享缓存的存入、导出 | `add_cache_file` 将工作区文件存入共享缓存并返回 `hash_name`。`export_cache_file` 按 `hash_name` 导出并返回工作区相对路径。 |

`list_dir`、`rg`、`read_file` 返回 `truncated=true` 时，当前结果只包含一部分内容。


### edit_file 使用示例

下面的 `run_external_tool` 调用把 `notes.txt` 第 2 行的 `待确认` 改为 `已确认`。

```json
{
  "source_name": "basic_ops",
  "tool_name": "edit_file",
  "arguments": {"path": "notes.txt", "patch": "@@ -2 +2 @@\n-待确认\n+已确认"}
}
```

`patch` 从 `@@` 段头开始。旧行和上下文全部匹配后才会写入。匹配失败时重新读取相关行，再生成补丁。

---

## 下载文件

- 用 `download_file` 下载已知的 HTTP(S) 文件直链，单个文件最多 64 MiB。保存到工作区时传 `path`，直接存入共享缓存时传 `to_cache=true`。
- 成功时取工作区相对 `path` 或缓存 `hash_name`，`size` 是字节数。失败时查看异常中的 `message` 和 `status_code`。

---

## 查看图片

调用 `read_image`，用 `path` 读取工作区图片，或用 `hash_name` 读取缓存图片，二者选一。返回的 `reference_id` 用来在后续上下文中找到对应图片。

---

## 终端工具

终端工具具有一定危险性，并非所有 Agent 都有权限使用，日常操作优先使用独立的普通工具，仅在复杂任务时可尝试使用终端。  
列目录、读写、编辑、移动、复制和删除文件时，优先使用对应的文件工具。需要运行程序、执行管道或使用系统命令时，再开启终端。  
终端中根目录 **不再默认是** Agent 工作区路径，具体以终端启动时传入的路径为准，使用时必须先确保路径无误。  
你能直接操控工作区外的文件，**必须谨慎**，工作区目录默认为当前 Agent 下的 `TEMP` 目录。


### 如何填写路径

- **文件工具和 `open_shell.cwd`** 以工作区为基准。`cwd="."` 从 TEMP 根目录启动，`cwd="notes"` 从已存在的 `notes` 子目录启动。
- **`write_stdin` 里的命令** 由 Shell 解释路径。`.` 和 `./` 指 Shell 当时所在的目录。执行 `cd` 或 `Set-Location` 后，后续相对路径会从新位置解析。
- **先确认当前目录。** Bash 用 `pwd`，PowerShell 用 `Get-Location`。确认位于 TEMP 根目录后，Bash 中可用 `'./images/example.png'`，PowerShell 中可用 `'.\images\example.png'`。  
  Docker 中也可直接用 `'/workspace/images/example.png'`。位于其他目录时，使用已核对的完整绝对路径。
- **删除或覆盖前核对目标。** 先用只读命令确认实际路径，再指定完整的文件名或子目录名。  
  PowerShell 处理具体路径时用 `-LiteralPath`，路径含空格时加引号。  
  禁止把 `.`、`./`、`..`、`/workspace`、`/`、`\` 或盘符根目录（如 `C:\`）作为递归删除目标，也不要用通配符代替待删除的目标。  
  路径未确认时，改用文件工具核对。


### 会话操作

1. 用 `open_shell` 创建终端并取得 `object_id`。
2. 首次向这个终端发送命令前，必须用 `object_method_executor` 调用 `get_shell_type`，传 `arguments={}`。拿到 `powershell` 或 `bash` 后，使用对应的命令和路径语法。
3. 如果终端类型是 `powershell`，需要注意编码问题。即使输入编码已经默认设置为 `utf-8`，但 `powershell 5.x.x` 默认写入文件编码依旧是 `GBK` 并且带 BOM，需要做对应的处理。
4. 用 `object_method_executor` 调用该对象的 `write_stdin`。传 `arguments={"text": "echo ready"}` 时，工具会默认追加换行。  
   返回的 `bytes_written` 是写入字节数，命令输出另行读取。
5. 用 `read_output` 读取输出。`tail_lines=20` 取最近 20 行，`lines` 每项含行号 `line`、来源 `stream`（`stdout` 或 `stderr`）、正文 `text`。`partial=true` 表示该条是行片段。
   用 `next_cursor` 作为下次的 `from_line`。`gap=true` 表示旧输出已淘汰，可从 `first_available_line` 继续。`last_available_line` 是缓冲区末行，`truncated=true` 表示单次返回受限。`timeout_seconds` 最长可等 30 秒。
6. 用完后对同一个 `object_id` 调用 `close`，从 `returncode` 取得 Shell 退出码。

短命令可以用默认的 `manual` 模式主动读取。需要自动获取输出时，在创建终端时选 `on_output`，或用 `interval` 配合 `interval_seconds` 定期检查。  
自动事件的 `content` 中，`type="shell_output"` 的项包含与 `read_output` 相同的输出字段。用 `reference_id` 关联会话，用 `object_id` 执行对象方法。

终端就绪后默认存活 900 秒。长任务可以在开启时指定 `ttl_seconds`，读写期间照常计时。  
`read_output` 的 `running` 和 `returncode` 描述 Shell 进程状态，判断某条命令是否结束时应检查该命令的输出。

