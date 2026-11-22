---
name: skill_installer
description: 提供 SKILL 的各种操控方法，包括 `安装/加载/卸载`。需要操作 SKILL 时使用。
origin: TIYA
version: 0.2.0
metadata:
  category: builtin
  owner: agent-core
---

# SKILL 管理

## 推荐使用方式

1. 调用前用 `load_external_tool` 查询参数，传 `source_name="skill_installer"` 和对应的 `tool_name`。执行时用 `run_external_tool`，把参数放进 `arguments`。
2. 已知 SKILL 名称时，先用 `load_skill` 获取标题树，再用 `get_skill_content` 读需要的章节。需要找 SKILL 时，先用 `list_skills`。
3. 需要在运行中添加外置工具时，用 `install_skill` 安装整个目录。安装后用 `list_external_tools` 确认哪些工具已注册，再按外置 SKILL 的名称查询和调用工具。

## 管理工具

| 目标 | 工具与用法 |
| --- | --- |
| 列出 SKILL | `list_skills`，无需参数。返回 `[{SKILL 名称: 简介}, ...]`。 |
| 检查目录 | `is_skill`，传 `skill_path`。返回布尔值，检查目录是否含有效的 `SKILL.md`。能否安装还取决于 Agent level 和名称是否冲突。 |
| 安装 SKILL | `install_skill`，传目录 `path`。返回安装后的 SKILL 列表。 |
| 查看目录标题 | `load_skill`，传 `skill_name`。返回以 SKILL 名称为根键的标题树。 |
| 读取说明 | `get_skill_content`，传 `skill_name` 和 `title_tree`。返回 Markdown 文本，标题不匹配时会给出错误说明。 |
| 卸载 SKILL | `uninstall_skill`，传 `skill_name`。Agent 私有 SKILL 会移入停用目录，并从当前 Agent 注销工具。内置和共享 SKILL 受保护。返回卸载后的 SKILL 列表。 |

## 按标题读取示例

先用 `load_skill` 获取标题树，只保留需要的分支。将某个标题的值设为 `{}` 会读取该标题下的全部内容。整个 `title_tree` 传 `{}` 会读取全文。

下面的 `run_external_tool` 调用只读取本 SKILL 的「推荐使用方式」。

```json
{
  "source_name": "skill_installer",
  "tool_name": "get_skill_content",
  "arguments": {
    "skill_name": "skill_installer",
    "title_tree": {"skill_installer": {"SKILL 管理": {"推荐使用方式": {}}}}
  }
}
```

## 安装与路径

`SKILL.md` 是必需文件，YAML 头部至少包含 `name` 和 `description`。外置 SKILL 要提供 Python 工具时，将入口放在 `tools/__init__.py`，可用 `__all__` 指定导出。`tools.json` 可选，用于配置 `agent_levels`、工具黑白名单及执行设置。

- `install_skill` 和 `is_skill` 的相对路径以当前 Agent 工作区为基准，`.` 表示根目录。例如从工作区安装时传 `path="./my_skill"`。从已知的外部目录安装时可传绝对路径。
- 内置、共享和已在当前 Agent 私有安装目录中的 SKILL 原地加载。其他位置的包会自动复制到私有安装目录。安装后通过 `skill_name` 查看或卸载。
- 安装外置 SKILL 时，符合配置的附属工具立即注册，无需重启。Python 工具包在宿主进程中导入，只安装可信来源。