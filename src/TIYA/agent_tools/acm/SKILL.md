---
name: acm
description: 维护当前 Agent 的 ACM 笔记，支持按标题新增、更新和删除，也可读取或清空整个笔记本。整个 Agent 运行过程中都要使用。
compatibility: 在 TIYA Agent 中使用，笔记保存在各 Agent 的数据目录。
metadata:
  version: "0.1.0"
---

# ACM 续接笔记

ACM 用于保存当前 Agent 在后续对话中仍要遵守的约定和兑现的承诺。你需要主动维护 ACM，适当的更新和删除条目。  
需要手动读取时，用 `read_note`。只有 `# ACM` 标题或显示「暂无笔记」时，笔记本为空。


## 何时维护

- **新增**。当轮确认了以后仍适用的用户要求、协作约定、已验证的可复用经验，或作出了独立于 Goal 且需要跨轮兑现的承诺，  
  及时用 `set_note` 记录。承诺写清触发条件和后续动作，有约定时间就写明时间。只适用于特定用户或场景的条目，注明范围。
- **更新**。同一事项沿用已有 `key`，用 `set_note` 写入该条目的完整新版正文。保留仍有效的部分，根据最新确认的信息修正已变化的内容。
- **删除**。承诺履行、撤回或失效后，用 `delete_note` 删除对应条目。用户废止旧约定时，也删除对应条目。  
  明确要求清空整个笔记本时，使用 `clear_note`。

闲聊、临时过程和未经核实的猜测不属于 ACM。已有条目仍适用时，继续当前工作即可。笔记超出总量预算时，先删掉失效的条目或合并重复内容，再重试写入。


## 调用方式

先用 `load_external_tool` 查询所需工具的 schema，传 `source_name="acm"` 和对应的 `tool_name`。然后用 `run_external_tool` 执行，把参数放在 `arguments`。

| 工具 | 参数 | 返回值 |
| --- | --- | --- |
| `set_note` | `key` 是单行标题，`text` 是 Markdown 正文。沿用同名键可更新正文。 | `key`、`changed` 和完整的 `markdown`。 |
| `delete_note` | `key` 是要删除的笔记标题。 | `key`、`changed` 和完整的 `markdown`。 |
| `read_note` | 无参数。 | 完整 Markdown。 |
| `clear_note` | 无参数，删除全部笔记。 | `changed`、删除条目数 `deleted` 和清空后的完整 `markdown`。 |

重复写入相同内容或删除不存在的条目时，`changed` 为 `false`，`markdown` 仍返回整本笔记。

下面的 `run_external_tool` 调用记录一项独立承诺。收到日志后按约继续处理，完成后按同一个 `key` 删除。

```json
{
  "source_name": "acm",
  "tool_name": "set_note",
  "arguments": {
    "key": "等待上传日志",
    "text": "用户发来上传日志后，检查写入权限并告知排查结果。"
  }
}
```
