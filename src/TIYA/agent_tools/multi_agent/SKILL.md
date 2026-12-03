---
name: multi_agent
description: 与直属父 Agent 和子 Agent 通信，查看目标和任务，并在子 Agent 完成后关闭它。
---

# Multi Agent

用 `list_agent_neighbours` 查看直属父节点和直属子节点，取得它们的 Agent ID。

- `send_agent_message` 向直属邻居投递消息，返回消息是否受理。父节点的指令可以唤醒挂起的子节点，子节点的回报会等待父节点可处理后台输入。
- `get_agent_status` 读取邻居的最终目标、当前进展、Goal 摘要和正在执行的任务。
- `close_sub_agent` 关闭直属子节点及其后代。关闭前把需要保留的结果放到共享工作区或发回父节点。

