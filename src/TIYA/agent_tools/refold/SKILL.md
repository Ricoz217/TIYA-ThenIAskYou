---
name: refold
description: 用于查询、取回过往 Context 窗口中的信息。Agent 应优先从信息来源直接读取最新内容，仅当无法获取时，才使用本 SKILL 找回过往上下文。
compatibility: 在 TIYA Agent 中使用，只读取当前 Agent 保留的记录。
metadata:
  version: "0.1.0"
---

# REFOLD

缺少文件、工具结果或外部状态时，优先重新读取最新来源。需要核对当时的原话、参数、结果或决策依据时，再用 REFOLD。回读内容是历史资料，反映当时保存的状态。

## 查询目录

用 `load_external_tool` 查询 schema，传 `source_name="refold"` 和对应工具名，再用 `run_external_tool` 执行。

- `list_windows` 返回仍保留的旧窗口，最新的排在前面。每项包含序号 `index`、本地归档时间 `time` 和稳定的窗口标识 `window`。窗口可能继续增减，多次查询时可沿用标识。
- `list_entries` 只列目录。传 `window`、`goal_id`、`step_id` 或 `task_id` 中的一项。用窗口标识或序号直接选窗，`window=0` 表示当前窗口。
- 按 ID 查目录时，分别从 Goal 创建、步骤开始或任务创建定位。创建 Goal 时同时开启的第一步与 Goal 共用锚点。目录包含锚点，向前最多取 `tail` 条，按时间从旧到新返回。
- 带 `role` 的目录项对应一个 Prompt，它的 `id` 可直接用于回读。Goal、步骤和任务的创建条目带有各自的业务 ID，可用来查对应记录。创建事件以前的聊天可能只是时间上相邻。

两个目录接口的 `time` 都以 `YYYY-MM-DD HH:mm:ss` 显示。同一秒的条目仍按原发生顺序排列。

## 取回内容

`refold` 传下列 ID 中的一项。

| 参数 | 内容 |
| --- | --- |
| `prompt_id` | 指定 Prompt 的原始字符串表示。图片返回原记录的文字表示。 |
| `task_id` | 工具任务保存的参数、状态、结果和异常。 |
| `step_id` | 指定步骤及其关联的工具任务。 |
| `goal_id` | 指定 Goal、步骤及关联的工具任务。 |

工具返回 `text` 和 `next_offset`。有续读位置时，使用同一个定位参数，并把该位置传给 `offset`。需要精确引用某条普通对话时，先找目录里的 Prompt ID，再按该 ID 取回。

记录有保留期限。窗口或锚点丢失时，目录会报告未保留。Goal 或步骤仍在数据库中时，仍可用其 ID 查询已有记录，关联任务的原件可能已经清理。
