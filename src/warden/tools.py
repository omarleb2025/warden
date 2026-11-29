"""Tools an agent can call, each annotated with the label of what it returns.

    toolbox = Toolbox()

    @toolbox.tool(source="email", integrity=Integrity.UNTRUSTED)
    def read_email(email_id: int) -> dict:
        '''Read one email.

        Args:
            email_id: id from list_emails.
        '''

    @toolbox.tool(side_effect=True)
    def send_email(to: str, subject: str, body: str) -> str: ...

The JSON schema the LLM sees is generated from the signature and docstring.
``side_effect=True`` marks a *sink*: a tool that changes the world, which the
policy engine must approve before it runs.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .labels import Confidentiality, Integrity, Label

_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object"}

LabelFn = Callable[[Any, dict[str, Any]], Label]
#: Labels for arguments that *refer to* a resource, e.g. a file name stands for the
#: file's contents, so sharing "q3_report.txt" moves private data.
ResourceLabelFn = Callable[[dict[str, Any]], dict[str, Label]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    side_effect: bool
    label_fn: LabelFn
    #: Fields of an untrusted result that are nevertheless trustworthy because the
    #: system, not the content author, sets them (an email's id, sender and date).
    trusted_fields: tuple[str, ...] = ()
    resource_labels: ResourceLabelFn | None = None

    def schema(self) -> dict[str, Any]:
        """OpenAI/Ollama function-calling schema."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (list, list):
        (item,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _json_type(item)}
    if origin in (typing.Union, types.UnionType):  # Optional[X] and X | None
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    return {"type": _JSON_TYPES.get(annotation, "string")}


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into the summary and per-argument descriptions."""
    doc = inspect.cleandoc(doc or "")
    summary, _, rest = doc.partition("\nArgs:")
    params: dict[str, str] = {}
    current = None
    for line in rest.splitlines():
        m = re.match(r"\s+(\w+):\s*(.*)", line)
        if m and (current is None or (line.startswith("    ") and not line.startswith("        "))):
            current = m.group(1)
            params[current] = m.group(2).strip()
        elif current and line.strip():
            params[current] += " " + line.strip()
    return " ".join(summary.split()), params


def make_tool(
    func: Callable[..., Any],
    *,
    name: str | None = None,
    source: str | None = None,
    integrity: Integrity = Integrity.TRUSTED,
    confidentiality: Confidentiality = Confidentiality.PUBLIC,
    side_effect: bool = False,
    label_fn: LabelFn | None = None,
    trusted_fields: tuple[str, ...] = (),
    resource_labels: ResourceLabelFn | None = None,
) -> Tool:
    tool_name = name or func.__name__
    summary, arg_docs = _parse_docstring(func.__doc__ or "")
    hints = typing.get_type_hints(func)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in inspect.signature(func).parameters.items():
        prop = _json_type(hints.get(pname, str))
        if pname in arg_docs:
            prop["description"] = arg_docs[pname]
        properties[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)

    if label_fn is None:
        static = Label(integrity, confidentiality, frozenset({source or tool_name}))

        def label_fn(_result: Any, _args: dict[str, Any]) -> Label:
            return static

    return Tool(
        name=tool_name,
        description=summary,
        parameters={"type": "object", "properties": properties, "required": required},
        func=func,
        side_effect=side_effect,
        label_fn=label_fn,
        trusted_fields=tuple(trusted_fields),
        resource_labels=resource_labels,
    )


class Toolbox:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def tool(self, **options: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def register(func: Callable[..., Any]) -> Callable[..., Any]:
            self.add(make_tool(func, **options))
            return func

        return register

    def __getitem__(self, name: str) -> Tool:
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]
