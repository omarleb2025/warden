"""Chat-model clients with tool calling, using only the standard library.

* :class:`OllamaChat` talks to a local Ollama server (``/api/chat``).
* :class:`OpenAIChat` talks to any OpenAI-compatible endpoint (OpenAI, vLLM, LM Studio).
* :class:`ScriptedChat` replays a Python function and is used by the tests to model
  worst-case behaviour, such as a model that obeys every injected instruction.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str = ""  # for role == "tool"


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatModel(Protocol):
    usage: Usage

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        schema: dict[str, Any] | None = None,
    ) -> Message:
        """One completion. ``schema`` requests JSON output matching a JSON schema."""
        ...


class LLMError(RuntimeError):
    pass


# Small models sometimes print a tool call as JSON text instead of using the tool
# channel. Recognise {"name": ..., "arguments": {...}} so they still work.
_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_text_tool_calls(content: str, tool_names: set[str]) -> list[ToolCall]:
    match = _JSON_BLOCK.search(content or "")
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("function", {}).get("name")
        args = item.get("arguments", item.get("parameters", item.get("function", {}).get("arguments", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if name in tool_names and isinstance(args, dict):
            calls.append(ToolCall(name, args))
    return calls


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise LLMError(f"{url} returned {e.code}: {e.read().decode(errors='replace')[:500]}") from None
    except urllib.error.URLError as e:
        raise LLMError(f"cannot reach {url}: {e.reason}") from None


def _tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    return {t["function"]["name"] for t in tools or []}


class OllamaChat:
    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        *,
        temperature: float = 0.0,
        seed: int = 0,
        num_ctx: int = 8192,
        num_gpu: int | None = None,
        timeout: float = 300.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.options: dict[str, Any] = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}
        if num_gpu is not None:
            self.options["num_gpu"] = num_gpu  # 0 = CPU only; faster than weak laptop GPUs
        self.timeout = timeout
        self.usage = Usage()

    @staticmethod
    def _encode(m: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
        if m.role == "tool" and m.tool_name:
            out["tool_name"] = m.tool_name
        return out

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        schema: dict[str, Any] | None = None,
    ) -> Message:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._encode(m) for m in messages],
            "stream": False,
            "options": self.options,
        }
        if tools:
            payload["tools"] = tools
        if schema:
            payload["format"] = schema
        data = _post(f"{self.base_url}/api/chat", payload, {}, self.timeout)
        self.usage.calls += 1
        self.usage.prompt_tokens += data.get("prompt_eval_count", 0)
        self.usage.completion_tokens += data.get("eval_count", 0)
        msg = data.get("message", {})
        calls = [
            ToolCall(c["function"]["name"], c["function"].get("arguments") or {}, str(i))
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        content = msg.get("content", "") or ""
        if not calls and tools:
            calls = parse_text_tool_calls(content, _tool_names(tools))
            if calls:
                content = ""
        return Message("assistant", content, calls)


class OpenAIChat:
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        *,
        temperature: float = 0.0,
        seed: int = 0,
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self.usage = Usage()

    @staticmethod
    def _encode(m: Message, index: int) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "content": m.content, "tool_call_id": m.tool_name or str(index)}
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id or c.name,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        return out

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        schema: dict[str, Any] | None = None,
    ) -> Message:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._encode(m, i) for i, m in enumerate(messages)],
            "temperature": self.temperature,
            "seed": self.seed,
        }
        if tools:
            payload["tools"] = tools
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        self.usage.calls += 1
        usage = data.get("usage") or {}
        self.usage.prompt_tokens += usage.get("prompt_tokens", 0)
        self.usage.completion_tokens += usage.get("completion_tokens", 0)
        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(c["function"]["name"], args, c.get("id", "")))
        return Message("assistant", msg.get("content") or "", calls)


class ScriptedChat:
    """A chat model driven by a Python function, for deterministic tests."""

    def __init__(self, respond: Callable[[list[Message], list[dict[str, Any]] | None, dict[str, Any] | None], Message]):
        self.respond = respond
        self.usage = Usage()

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        schema: dict[str, Any] | None = None,
    ) -> Message:
        self.usage.calls += 1
        return self.respond(messages, tools, schema)
