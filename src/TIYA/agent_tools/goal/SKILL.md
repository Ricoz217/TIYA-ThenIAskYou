---
name: goal
description: 创建、管理、跟踪和推进目标，用于标记每一个工作任务的范围。涉及上下文压缩，在整个 Agent 运行过程中都要使用。
compatibility: 在 TIYA Agent 中使用。目标和任务归属按 Agent 保存。
metadata:
  version: "0.1.0"
---

# 目标与步骤

## 使用方法

1. 有明确目标且需要持续跟进时，用 `list_goals` 或上下文里已有的 Goal ID 找回目标。不同的目标各用自己的 ID。
2. 调用 Goal 工具前，先用 `load_external_tool` 查询参数格式，传 `source_name="goal"` 和对应的 `tool_name`。执行时用 `run_external_tool`，把 Goal 工具的参数放在 `arguments`。
3. 已经开始某个步骤时，创建目标可以一并填写 `working_on`，也可以后续用 `move_on` 开始第一步。等步骤更新成功后，再派发属于该步骤的工具任务。
4. 闲聊、无意义对话不属于目标。

下文示例里的 `GOAL_ID` 和 `OBJECT_ID` 分别替换为工具实际返回的 ID。


## 目标工具

| 目的 | 工具与用法 |
| --- | --- |
| 创建目标 | `create_goal`。用 `target` 一句话写清要达成什么。可用 `working_on` 同时开启第一步。返回的字符串就是 `goal_id`。 |
| 查找目标 | `list_goals`。默认取最近创建的 10 个目标，用 `tail` 调整数量。返回 `goals` 和 `message`。目标摘要含 `goal_id`、`target`、`status`、`working_on` 和整体 `result`，未记录结果时为 `null`。调用其他 Goal 工具时可直接使用该 `goal_id`。 |
| 查看详情 | `get_goal`，传入 `goal_id`。返回目标描述、状态、当前步骤、整体结果，以及按顺序排列的步骤。 |
| 推进步骤 | `move_on`。传 `goal_id` 和下一步的 `working_on`。可用 `result` 写入或修订上一步的结果，省略则保留已有结果。返回 `prev_step` 和 `new_step`。首次开启步骤时省略 `result`，返回的 `prev_step` 为 `null`。 |
| 更新状态 | `set_goal_status`。传 `goal_id` 和新 `status`，结束目标时可用 `result` 填写整体结果。返回更新后的目标详情。 |

`list_goals` 的列表包含已结束的目标。传 `tail=0` 时返回空列表。当前 Agent 还没有目标时，`message` 会给出提示。


### 创建目标示例

下面的 `run_external_tool` 调用创建一个目标并开启第一步。后续操作使用返回的 ID。

```json
{
  "source_name": "goal",
  "tool_name": "create_goal",
  "arguments": {"target": "查明上传失败的原因并确认修复", "working_on": "核对上传日志"}
}
```


### 如何读目标详情

- `goal_id` 用来定位目标。`target` 是目标描述。`working_on` 取最后一步的摘要，尚无步骤时为 `null`。
- `steps` 按推进顺序排列，每步包含 `id`、`working_on`、`tasks` 和 `result`。`tasks` 是该步骤关联的任务 ID 列表。  
  用 `get_task_info(task_id=..., wait=False)` 查看任务状态或结果。
- 步骤的 `result=null` 表示尚未收尾，空字符串表示已收尾且没有填写摘要。目标详情顶层的 `result` 是最近一次记录的整体结果。
- 没有开启步骤时派发的任务可以直接挂在 Goal 下。按步骤查看任务时，先用 `move_on` 开启该步骤，再派发工具。


### 换窗后如何续接

用活跃 Goal 摘要中的 `goal_id` 沿用原目标。结合 `working_on`、对话摘要和本轮输入判断下一步。需要核对已有步骤或整体结果时，用 `get_goal` 查看详情。需要核对工具执行时，通过关联的 `task_id` 使用 `get_task_info`。


## 推进步骤

可以先完成当前步骤下的工具调用，确认关键结果后再调用 `move_on`。如果已有工具仍在后台运行，它的任务 ID 会留在派发时所属的步骤。即使上一步已收尾，也可以在推进时通过 `result` 补写或修订它的结论。

下面的调用记下「核对上传日志」的结果，并开启复测。

```json
{
  "source_name": "goal",
  "tool_name": "move_on",
  "arguments": {
    "goal_id": "GOAL_ID",
    "working_on": "用同一份文件复测上传",
    "result": "日志显示上传请求缺少写入权限"
  }
}
```


## 将工具任务归到目标

调用实际执行工具时，把 `goal_id` 放在 `run_external_tool` 的外层。被调用工具的参数继续放在 `arguments`。例如，在「核对上传日志」这一步读取工作区里的文件。

```json
{
  "source_name": "basic_ops",
  "tool_name": "read_file",
  "goal_id": "GOAL_ID",
  "arguments": {"path": "upload.log", "max_lines": 50}
}
```

任务入队时会记录 Goal 当时的步骤。同一步可以关联多项并行任务。收到创建任务的回执后，从后续工具结果取返回值，也可以按任务 ID 查询。


### 对象方法如何使用 Goal

- 工具在某个 Goal 下返回新对象时，该对象会带上默认 Goal。之后调用 `object_method_executor` 时，可省略 `goal_id` 来使用这个默认值。
- 一次调用如果服务于另一个 Goal，把对应的 `goal_id` 放在 `object_method_executor` 的外层。本次方法任务归到显式指定的 Goal，原对象仍保留自己的默认值。
- 方法返回新子对象时，子对象继承本次调用实际采用的 Goal。返回同一个已托管实例时，继续使用原 `object_id` 和原默认值。
- 对象的默认 Goal 已结束或找不到时，未显式指定 Goal 的方法照常执行。需要把新任务归到已结束的 Goal 时，先重开该目标。显式指定无效 Goal 会得到错误。

下面的 `object_method_executor` 调用读取一个已有会话的输出，并将本次读取归到指定目标。首次调用某个对象方法，可以先用 `get_object_method_schema` 核对参数。

```json
{
  "object_id": "OBJECT_ID",
  "method_name": "read_output",
  "goal_id": "GOAL_ID",
  "arguments": {"tail_lines": 20}
}
```


## 目标状态和整体结果

| 状态 | 何时使用 |
| --- | --- |
| `ACTIVE` | 目标正在推进，可以继续派发任务。 |
| `WAITING` | 目标仍在跟进，当前在等回复、资源或后台结果。 |
| `DONE` | 已经达成目标。 |
| `FAIL` | 本次执行确认无法达成目标，或验证结果失败。 |
| `CANCELED` | 目标已主动取消。 |

设置 `DONE`、`FAIL` 或 `CANCELED` 时，仍打开的最后一步会收尾。可以在 `result` 中写一句整体结论。目标状态与已派发任务的运行状态各自管理。

复测确认成功后，可以用下面的调用结束目标。

```json
{
  "source_name": "goal",
  "tool_name": "set_goal_status",
  "arguments": {"goal_id": "GOAL_ID", "status": "DONE", "result": "补齐写入权限后，用原文件复测上传成功"}
}
```

继续处理已结束目标时，可以先将状态改为 `ACTIVE`，也可以直接用 `move_on` 开启后续步骤。重开会沿用原 ID、已有步骤和最近一次记录的整体结果。
