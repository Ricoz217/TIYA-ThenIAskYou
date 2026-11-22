from __future__ import annotations

import copy
import json

from ..config_model import Params
from ..model import (
    Context,
    ImagePrompt,
    MediaRef,
    SystemPrompt,
    TextPrompt,
    ToolCall,
    ToolInput,
    ToolResponse,
)
from .base import Provider, Result, StreamText, merge_headers
from .common import attach_native, image_label, native_items, tool_arguments


class Messages(Provider):
    error_dialect = "anthropic"

    def accepts_image_files(self) -> bool:
        """声明图片 file_id 的协议能力；通用 Files 存在不等于支持图片引用。"""
        return True

    def headers(self):
        headers = {
            "x-api-key": self.route.token,
            "anthropic-version": self.route.provider_options.get(
                "anthropic_version", "2023-06-01"
            ),
            **self.route.headers,
        }
        if self.route.files and self.route.files.provider_options.get("anthropic_beta"):
            headers.setdefault(
                "anthropic-beta", self.route.files.provider_options["anthropic_beta"]
            )

        return merge_headers(headers, self.route.client_params.get("headers"))

    def encode(self, context: Context, media: dict[str, list[MediaRef]]) -> Params:
        """编码 Messages，并默认请求服务端自动选择缓存点；不修改 Context。

        每次请求补充顶层 cache_control，不在客户端维护缓存节点或遍历选点。
        llm_params 的原生值优先；连接 prompt_caching:false 只关闭默认补充，
        供已经隐式缓存或不支持该字段的兼容服务使用。不上传或发送网络请求。
        """
        messages, tools, system, covered = [], [], "", set()
        message_index = {message.id: message for message in context}
        for prompt in context:
            if prompt.id in covered:
                continue

            native = native_items(prompt, "anthropic_api", self.route.scope, message_index)
            if native:
                messages.append(
                    {"role": "assistant", "content": copy.deepcopy(native["items"])}
                )
                covered.update(native["projection_ids"])
                continue

            if isinstance(prompt, SystemPrompt):
                system = prompt.text
                continue

            if isinstance(prompt, ToolInput):
                tool = dict(prompt.tool_payloads["anthropic"])
                tool["name"] = prompt.function_name
                tool.pop("returns", None)
                tools.append(tool)
                continue

            role = "user" if isinstance(prompt, ToolResponse) else prompt.role
            if isinstance(prompt, ToolCall):
                content = [
                    {
                        "type": "tool_use",
                        "id": prompt.call_id,
                        "name": prompt.function_name,
                        "input": prompt.arguments,
                    }
                ]

            elif isinstance(prompt, ToolResponse):
                content = [
                    {
                        "type": "tool_result",
                        "tool_use_id": prompt.call_id,
                        "content": json.dumps(prompt.response, ensure_ascii=False, indent=2),
                    }
                ]

            elif isinstance(prompt, TextPrompt):
                content = [{"type": "text", "text": prompt.text}]

            elif isinstance(prompt, ImagePrompt):
                refs = media[prompt.id]
                content = []
                label = image_label(prompt.name, len(refs))
                if label:
                    content.append({"type": "text", "text": label})

                for ref in refs:
                    if ref.kind == "remote":
                        source = {"type": "file", "file_id": ref.value}

                    elif ref.kind == "url":
                        source = {"type": "url", "url": ref.value}

                    else:
                        source = {
                            "type": "base64",
                            "media_type": ref.mime_type,
                            "data": ref.value,
                        }

                    content.append({"type": "image", "source": source})

            else:
                raise ValueError(f"未知 Prompt 类型: {type(prompt)}")

            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(content)

            else:
                messages.append({"role": role, "content": content})

        payload: Params = {
            **copy.deepcopy(self.route.model_params),
            "model": self.route.model,
            "messages": messages,
        }

        if system:
            payload["system"] = system

        if tools:
            payload["tools"] = tools

        if self.route.provider_options.get("prompt_caching", True) is not False:
            payload.setdefault("cache_control", {"type": "ephemeral"})

        return payload

    def decode(self, body: Params) -> Result:
        """解析 Anthropic Messages 文本、工具和原生记录；返回图片交给通信层落盘。"""
        self.check_body(body)
        if body.get("stop_reason") == "refusal":
            reasons: list[str] = []
            blocks = body.get("content")
            if isinstance(blocks, list):
                for block in blocks:
                    if isinstance(block, dict):
                        text = block.get("text")
                        if isinstance(text, str):
                            reasons.append(text)

            self.refuse("".join(reasons), body)

        if not isinstance(body.get("content"), list):
            raise ValueError("Messages 响应缺少 content")

        result = Result(
            response_id=body.get("id", ""),
            native=copy.deepcopy(body.get("content", [])),
            reported_model=body.get("model", ""),
        )

        for block in result.native:
            if block.get("type") == "text":

                result.prompts.append(TextPrompt("assistant", block.get("text", "")))
            elif block.get("type") == "tool_use":
                result.prompts.append(
                    ToolCall(block["name"], block["id"], tool_arguments(block["input"]))
                )

        if result.native and not result.prompts:
            result.prompts.append(TextPrompt("assistant", ""))

        usage = body.get("usage") or {}
        if "input_tokens" in usage:
            result.usage["input"] = (
                usage["input_tokens"]
                + usage.get("cache_read_input_tokens", 0)
                + usage.get("cache_creation_input_tokens", 0)
            )

        for source, target in (
            ("output_tokens", "output"),
            ("cache_read_input_tokens", "cached"),
            ("cache_creation_input_tokens", "cache_write"),
        ):
            if source in usage:
                result.usage[target] = usage[source]

        result.raw_usage = usage
        attach_native(result, "anthropic_api", self.route.scope)
        return result

    def stream_decoder(self) -> MessagesStream:
        """为单次请求创建独立流式解码器，不复用上一轮的输出或 usage。"""
        return MessagesStream(self)

    def usage_result(self, raw: Params) -> Result:
        """将供应商真实用量转换为统一字段，缺失值保持缺失。"""
        return self.decode({"content": [], "usage": raw})


class MessagesStream:
    def __init__(self, provider: Messages) -> None:
        self.provider = provider
        self.blocks, self.arguments, self.usage = {}, {}, {}
        self.partial, self.complete = False, False
        self.identifier = ""
        self.model = ""
        self.final: Params | None = None
        self.stop_reason: str | None = None

    def feed(self, event: Params) -> list[StreamText]:
        """接收一个原生事件；输出出现后设置 partial，损坏流仍保留已知 usage。"""
        self.provider.check_body(event)
        kind = event.get("type")
        if kind == "message_start":
            self.identifier = event.get("message", {}).get("id", "")
            self.model = event.get("message", {}).get("model", "")
            self.usage.update(event.get("message", {}).get("usage") or {})

        elif kind == "content_block_start":
            block = copy.deepcopy(event["content_block"])
            self.blocks[event["index"]] = block
            self.partial = (
                self.partial or block.get("type") != "text" or bool(block.get("text"))
            )

        elif kind == "content_block_delta":
            self.partial = True
            index, delta = event["index"], event["delta"]
            block = self.blocks[index]
            if delta.get("type") == "input_json_delta":
                self.arguments[index] = (
                    self.arguments.get(index, "") + delta["partial_json"]
                )

            else:
                for key in ("text", "thinking", "signature"):
                    if key in delta:
                        block[key] = block.get(key, "") + delta[key]

        elif kind == "message_delta":
            self.usage.update(event.get("usage") or {})
            delta = event.get("delta")
            if isinstance(delta, dict):
                stop_reason = delta.get("stop_reason")
                if isinstance(stop_reason, str):
                    self.stop_reason = stop_reason

        elif kind == "message_stop":
            self.complete = True

        elif "content" in event and kind == "message":
            self.final = event
            self.complete = True
            self.partial = True

        if kind == "content_block_start":
            content_block = event["content_block"]
            if content_block.get("text"):
                return [StreamText(content_block["text"])]

            if content_block.get("thinking"):
                return [StreamText(content_block["thinking"], reasoning=True)]

        if kind == "content_block_delta":
            delta = event["delta"]
            if delta.get("text"):
                return [StreamText(delta["text"])]

            if delta.get("thinking"):
                return [StreamText(delta["thinking"], reasoning=True)]

        return []

    def finish(self) -> Result:
        """聚合本次流式结果，保留 complete 状态；不补造缺失的结束事件。"""
        if self.final is not None:
            return self.provider.decode(self.final)

        for index, arguments in self.arguments.items():
            self.blocks[index]["input"] = tool_arguments(arguments)

        result = self.provider.decode(
            {
                "id": self.identifier,
                "model": self.model,
                "content": [self.blocks[k] for k in sorted(self.blocks)],
                "usage": self.usage,
                "stop_reason": self.stop_reason,
            }
        )
        result.complete = self.complete
        return result
