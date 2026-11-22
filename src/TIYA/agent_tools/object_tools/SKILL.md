---
name: object_tools
description: 提供对托管对象的管理操作、包括对象工具的 schema 获取。当使用到对象工具、进行对象管理操作时时使用本 SKILL。
compatibility: 在 TIYA Agent 中使用。
metadata:
  version: "0.1.0"
---

# 托管对象

## 使用方法

1. 工具返回托管对象时，保留它给出的 `object_id`。ID 只在创建它的 Agent 当前运行期间有效，过期或回收后需要重新创建对象。
2. 查询或管理对象时，先用 `load_external_tool` 获取参数格式，传 `source_name="object_tools"` 和对应的 `tool_name`。再用 `run_external_tool` 调用同一个工具，把参数放进 `arguments`。
3. 执行对象本身的方法时，直接调用 `object_method_executor`。已有 ID 和已知参数时，可以直接执行。

以下示例中的 `OBJECT_ID` 替换为工具实际返回的 ID。

## 查找对象和方法

| 目标 | 工具与用法 |
| --- | --- |
| 找回对象 ID | `get_active_object_list`，无需参数。`objects` 按「来源 SKILL → 创建对象的工具或方法 → ID 列表」分组，没有记录时为 `{}`。 |
| 查看对象详情 | `get_object_info`，传 `object_id`。`object_class_name` 是类名，`source_skill_name` 和 `source_tool_name` 标明来源。`attributes` 列出公开属性名，`methods` 列出已注册的方法名，`expired_at` 是续期后的到期时间。 |
| 核对方法参数 | `get_object_method_schema`，传 `object_id` 和 `method_name`。根据 `schema.parameters` 填参数，`schema.returns` 在可用时说明返回类型。 |

列表可能包含已到期但尚未回收的 ID。若详情或调用提示对象不存在或已过期，重新创建对象再继续。


### 查询方法参数示例

下面的 `run_external_tool` 调用查询一个现有 Shell 会话的 `read_output` 参数。

```json
{
  "source_name": "object_tools",
  "tool_name": "get_object_method_schema",
  "arguments": {"object_id": "OBJECT_ID", "method_name": "read_output"}
}
```


## 调用对象方法

下面的 `object_method_executor` 调用读取最近 20 行。无参方法传 `arguments={}`，参数中省略 `self` 或 `cls`。需要指定 Goal 时，把 `goal_id` 放在 `arguments` 外层。

```json
{
  "object_id": "OBJECT_ID",
  "method_name": "read_output",
  "arguments": {"tail_lines": 20}
}
```

- 收到任务创建回执时，从后续工具结果取实际结果。结果中的 `object_id` 指本次调用的对象，成功返回值在 `result` 中。遇到错误时看 `exceptions` 和 `message`。
- 方法返回可托管的对象时，`message` 会说明已经转换，`result` 就是可继续使用的 `object_id` 字符串。同一实例仍有效时，框架会复用原 ID。


## 读取和修改属性

- 先用 `get_object_info` 查看属性名。调用 `get_attr` 时传 `object_id` 和 `attribute`，从 `value` 取可 JSON 序列化的值。如果属性是 `@property`，读取时会执行 getter。
- `set_attr` 额外传 `value`，成功后从 `new_value` 查看本次传入的值。它只允许修改已有且可写的公开属性。需要确认实际存储值时，再用 `get_attr` 读取。


## 续期和回收

托管对象默认从最近一次成功操作起计算 TTL，初始值由 Agent 配置决定，默认 3600 秒。查询详情、查询方法参数、读写属性和执行对象方法成功后都会按当前 TTL 续期。列出对象不会续期。业务对象还可以有独立的寿命，例如 `basic_ops` 的 Shell 会话。

| 目标 | 工具与用法 |
| --- | --- |
| 更改 TTL | `renew_object`，传 `object_id` 和有限正数 `new_ttl`（秒），从当前时间重新计时。返回新 `ttl` 和 `expires_at`。只能续期尚未到期的对象。 |
| 回收单个对象 | `kill_object`，传 `object_id`。结果中的 `object_id` 是包含请求 ID 的列表。 |
| 批量回收 | `kill_object_many`，传来源 `skill_name`。要缩小范围，用 `method_name` 填对象详情中的 `source_tool_name`。省略它会回收该来源 SKILL 下的所有对象。返回匹配的 `object_id` 列表，无匹配时为空。 |

回收前先核对 ID 或来源。回收会使 ID 失效，并尝试调用对象的 `close()`。如果需要业务关闭的返回值，例如 Shell 的退出码，先通过对象方法取得结果。
