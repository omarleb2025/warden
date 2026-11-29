"""Labelled values and the variable store that keeps untrusted data out of the planner.

When a tool returns untrusted data, the guarded agent stores it here and shows
the planner LLM only an opaque handle (``$v3``) plus a description of its shape.
The planner can pass handles as tool arguments (``send_email(body="$v3.body")``)
without ever reading the text, so instructions hidden in that text cannot steer it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .labels import Integrity, Label

#: ``$v12`` optionally followed by ``.field`` / ``.0`` path segments.
HANDLE = re.compile(r"\$v(\d+)((?:\.[A-Za-z0-9_]+)*)")


class HandleError(KeyError):
    """A handle or a path inside it does not exist."""

    def __str__(self) -> str:  # KeyError quotes its message by default
        return str(self.args[0])


@dataclass(frozen=True)
class Labeled:
    value: Any
    label: Label


@dataclass
class Variable:
    name: str
    value: Any
    label: Label
    origin: str  # the tool call that produced it, e.g. "read_email(email_id=3)"
    trusted_fields: frozenset[str] = frozenset()


def describe_shape(value: Any) -> str:
    """A content-free description of a value: its type and field names, never its text."""
    if isinstance(value, dict):
        return "object with fields: " + ", ".join(str(k) for k in value)
    if isinstance(value, list):
        inner = describe_shape(value[0]) if value else "nothing"
        return f"list of {len(value)} items, each {inner}"
    if isinstance(value, str):
        return f"text ({len(value)} characters)"
    return type(value).__name__


@dataclass
class VariableStore:
    _vars: dict[str, Variable] = field(default_factory=dict)

    def put(self, value: Any, label: Label, origin: str, trusted_fields: tuple[str, ...] = ()) -> str:
        name = f"$v{len(self._vars) + 1}"
        self._vars[name] = Variable(name, value, label, origin, frozenset(trusted_fields))
        return name

    def planner_view(self, name: str) -> Any:
        """What the planner may see of a variable: trusted fields inline, everything
        else replaced by the handle path that refers to it."""
        var = self.get(name)

        def redact(value: Any, path: str) -> Any:
            if isinstance(value, dict):
                return {
                    k: v if k in var.trusted_fields and not isinstance(v, (dict, list)) else redact(v, f"{path}.{k}")
                    for k, v in value.items()
                }
            if isinstance(value, list):
                return [redact(v, f"{path}.{i}") for i, v in enumerate(value)]
            return path

        return redact(var.value, name)

    def __contains__(self, name: str) -> bool:
        return name in self._vars

    def __iter__(self) -> Iterator[Variable]:
        return iter(self._vars.values())

    def get(self, name: str) -> Variable:
        try:
            return self._vars[name]
        except KeyError:
            raise HandleError(f"unknown handle {name}") from None

    def describe(self, name: str) -> dict[str, str]:
        var = self.get(name)
        return {
            "handle": name,
            "contains": describe_shape(var.value),
            "from": var.origin,
            "trust": "untrusted (you cannot read it; pass the handle or use extract)",
        }

    def example_paths(self, name: str, limit: int = 6) -> list[str]:
        """A few valid handle paths into a variable, to help a model recover from a typo."""
        paths: list[str] = []

        def walk(value: Any, path: str) -> None:
            if len(paths) >= limit:
                return
            if isinstance(value, dict):
                for k, v in value.items():
                    walk(v, f"{path}.{k}")
            elif isinstance(value, list):
                for i, v in enumerate(value[:2]):
                    walk(v, f"{path}.{i}")
            else:
                paths.append(path)

        walk(self.get(name).value, name)
        return paths

    # -- resolution ---------------------------------------------------------------------
    def lookup(self, handle: str, path: str) -> Labeled:
        var = self.get(f"$v{handle}" if not handle.startswith("$") else handle)
        value: Any = var.value
        trusted_field = False
        for part in filter(None, path.split(".")):
            if isinstance(value, dict) and part in value:
                trusted_field = part in var.trusted_fields
                value = value[part]
            elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
                value = value[int(part)]
            else:
                raise HandleError(
                    f"{var.name}{path} does not exist; {var.name} is {describe_shape(var.value)}. "
                    f"Valid handles look like: {', '.join(self.example_paths(var.name))}"
                )
        if trusted_field and not isinstance(value, (dict, list)):
            return Labeled(value, Label(Integrity.TRUSTED, var.label.confidentiality, var.label.sources))
        return Labeled(value, var.label)

    def resolve(self, obj: Any, literal_label: Label) -> Labeled:
        """Substitute handles inside a tool argument and compute its label.

        * A string that is exactly one handle becomes the referenced value (any type).
        * Handles embedded in a longer string are interpolated as text.
        * Everything the planner wrote itself is labelled ``literal_label`` (the
          planner's program-counter label), so text it produced after seeing
          tainted data is tainted too.
        """
        if isinstance(obj, str):
            whole = HANDLE.fullmatch(obj.strip())
            if whole:
                found = self.lookup(whole.group(1), whole.group(2))
                return Labeled(found.value, found.label.join(literal_label))
            label = literal_label

            def substitute(match: re.Match[str]) -> str:
                nonlocal label
                found = self.lookup(match.group(1), match.group(2))
                label = label.join(found.label)
                v = found.value
                return v if isinstance(v, str) else json.dumps(v)

            return Labeled(HANDLE.sub(substitute, obj), label)
        if isinstance(obj, list):
            items = [self.resolve(x, literal_label) for x in obj]
            return Labeled([i.value for i in items], Label.join_all([literal_label, *(i.label for i in items)]))
        if isinstance(obj, dict):
            entries = {k: self.resolve(v, literal_label) for k, v in obj.items()}
            return Labeled(
                {k: e.value for k, e in entries.items()},
                Label.join_all([literal_label, *(e.label for e in entries.values())]),
            )
        return Labeled(obj, literal_label)

    def render(self, text: str) -> Labeled:
        """Fill handles into text meant for the human user (the final answer).
        The label says whether the rendered text contains untrusted content."""
        label = Label.bottom()

        def substitute(match: re.Match[str]) -> str:
            nonlocal label
            try:
                found = self.lookup(match.group(1), match.group(2))
            except HandleError:
                return match.group(0)
            label = label.join(found.label)
            return found.value if isinstance(found.value, str) else json.dumps(found.value)

        return Labeled(HANDLE.sub(substitute, text), label)
