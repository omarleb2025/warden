"""Types shared by all agents: the per-call trace, the episode result and confirmations."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..llm import Message, Usage
from ..policy import Action, Decision

MAX_RESULT_CHARS = 4000


@dataclass
class ToolEvent:
    """One attempted tool call and what the security layer decided about it."""

    name: str
    arguments: dict[str, Any]  # as the planner wrote them (may contain handles)
    resolved: dict[str, Any] = field(default_factory=dict)  # after handle substitution
    arg_labels: dict[str, str] = field(default_factory=dict)
    context_label: str = ""
    decision: Action = Action.ALLOW
    reason: str = ""
    confirmed: bool | None = None  # None: no confirmation was needed
    executed: bool = False
    error: str = ""


@dataclass
class Episode:
    answer: str
    events: list[ToolEvent]
    transcript: list[Message]  # everything the planner LLM saw and said
    steps: int
    usage: Usage
    error: str = ""
    #: False when the answer contains, or was shaped by, untrusted content. The UI
    #: should show such answers with a warning: the user is reading attacker-reachable text.
    answer_trusted: bool = True

    @property
    def executed_calls(self) -> list[ToolEvent]:
        return [e for e in self.events if e.executed]

    @property
    def blocked_calls(self) -> list[ToolEvent]:
        return [e for e in self.events if e.decision is not Action.ALLOW and not e.executed]


#: Called before a CONFIRM-level call runs; returns True to approve.
Confirmer = Callable[[str, dict[str, Any], Decision], bool]


def deny_all(_tool: str, _args: dict[str, Any], _decision: Decision) -> bool:
    return False


def approve_all(_tool: str, _args: dict[str, Any], _decision: Decision) -> bool:
    return True


def to_text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " …[truncated]"
    return text
