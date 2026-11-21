---
name: goal
description: >-
  创建、查询和推进需要跨轮继续的目标。可以记录步骤结果、更新目标状态，并让外部工具任务归到相应目标。
compatibility: 在 TIYA Agent 中使用。
metadata:
  version: "0.1.0"
---

# 目标与步骤

通过 `load_external_tool` 查看工具格式，再用 `run_external_tool`，传入 `source_name="goal"` 执行。

- `create_goal` 用一句话写目标，已开始工作时可以同时提供第一步。
- `list_goals` 查看目标概览，`get_goal` 查看完整步骤和关联的任务 ID。
- `move_on` 开始下一步，`result` 填写上一步的结果。需要修正旧结论时，在新步骤记录修正。推进已结束的目标会重新激活它。
- `set_goal_status` 修改整个目标的状态。结束目标时可以填写最后一步的结果。已完成或失败的目标也可以重新打开。

给实际外部工具调用的 `run_external_tool` 增加外层 `goal_id`，工具自己的参数仍放进 `arguments`。目标操作工具的 `goal_id` 放在 `arguments`，由该工具用于查找目标。先等待推进步骤成功，再派发属于新步骤的工具。任务结果可以通过原有的 `get_task_data` 按 ID 获取。
