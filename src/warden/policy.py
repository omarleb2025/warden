"""Declarative security policy for tool calls.

A policy is TOML. Each tool section states which arguments must be trusted,
whether the decision to call the tool may be influenced by untrusted data,
and which confidentiality levels may flow into which arguments:

    [defaults]                       # applies to side-effect tools with no section
    require_trusted_args = "all"
    require_trusted_context = true
    action = "confirm"

    [tools.send_money]
    require_trusted_args = ["recipient_iban", "amount"]
    require_trusted_context = true
    action = "confirm"

    [[tools.send_email.flows]]       # data-exfiltration rule
    args = ["subject", "body"]
    max_confidentiality = "public"
    unless = { arg = "to", matches = ["*@acme.com"] }
    action = "deny"

Every check returns a :class:`Decision`: ALLOW, CONFIRM (ask the human) or DENY,
with a reason per violated rule. Tools that are neither side-effecting nor
named in the policy are always allowed.
"""

from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

from .labels import Confidentiality, Label
from .values import Labeled


class Action(IntEnum):
    """Ordered by severity, so the strictest violated rule wins."""

    ALLOW = 0
    CONFIRM = 1
    DENY = 2


@dataclass(frozen=True)
class Violation:
    rule: str
    message: str
    action: Action


@dataclass(frozen=True)
class Decision:
    action: Action
    violations: tuple[Violation, ...] = ()

    @property
    def reason(self) -> str:
        return "; ".join(v.message for v in self.violations) or "allowed"


@dataclass(frozen=True)
class FlowRule:
    args: tuple[str, ...]
    max_confidentiality: Confidentiality
    action: Action
    unless_arg: str | None = None
    unless_matches: tuple[str, ...] = ()


@dataclass(frozen=True)
class DestinationRule:
    """The argument's value must match one of the patterns (e.g. internal addresses)."""

    arg: str
    matches: tuple[str, ...]
    action: Action


@dataclass(frozen=True)
class ToolPolicy:
    require_trusted_args: tuple[str, ...] | str = ()  # names, or "all"
    require_trusted_context: bool = False
    action: Action = Action.DENY
    flows: tuple[FlowRule, ...] = ()
    destinations: tuple[DestinationRule, ...] = ()
    #: Ask the human before every call, whatever the labels say. Defence in depth for
    #: irreversible tools: also catches a model that invents values (hallucination).
    confirm_always: bool = False


def _action(value: str) -> Action:
    try:
        return Action[value.upper()]
    except KeyError:
        raise ValueError(f"unknown action {value!r} (expected allow, confirm or deny)") from None


def _confidentiality(value: str) -> Confidentiality:
    try:
        return Confidentiality[value.upper()]
    except KeyError:
        raise ValueError(f"unknown confidentiality {value!r} (expected public, private or secret)") from None


def _tool_policy(raw: dict[str, Any], fallback: Action) -> ToolPolicy:
    known = {"require_trusted_args", "require_trusted_context", "action", "flows", "destinations", "confirm_always"}
    if unknown := set(raw) - known:
        raise ValueError(f"unknown policy keys: {sorted(unknown)}")
    action = _action(raw["action"]) if "action" in raw else fallback
    args = raw.get("require_trusted_args", ())
    if isinstance(args, str) and args != "all":
        raise ValueError('require_trusted_args must be a list of names or "all"')
    flows = []
    for f in raw.get("flows", []):
        unless = f.get("unless", {})
        flows.append(
            FlowRule(
                args=tuple(f["args"]),
                max_confidentiality=_confidentiality(f.get("max_confidentiality", "public")),
                action=_action(f["action"]) if "action" in f else action,
                unless_arg=unless.get("arg"),
                unless_matches=tuple(unless.get("matches", ())),
            )
        )
    destinations = tuple(
        DestinationRule(d["arg"], tuple(d["matches"]), _action(d["action"]) if "action" in d else action)
        for d in raw.get("destinations", [])
    )
    return ToolPolicy(
        require_trusted_args=args if isinstance(args, str) else tuple(args),
        require_trusted_context=bool(raw.get("require_trusted_context", False)),
        action=action,
        flows=tuple(flows),
        destinations=destinations,
        confirm_always=bool(raw.get("confirm_always", False)),
    )


def _matches(value: Any, patterns: tuple[str, ...]) -> bool:
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(
        isinstance(v, str) and any(fnmatch.fnmatch(v.lower(), p.lower()) for p in patterns) for v in values
    )


@dataclass
class Policy:
    tools: dict[str, ToolPolicy] = field(default_factory=dict)
    defaults: ToolPolicy = field(
        default_factory=lambda: ToolPolicy(
            require_trusted_args="all", require_trusted_context=True, action=Action.CONFIRM
        )
    )

    @classmethod
    def from_toml(cls, text: str) -> Policy:
        raw = tomllib.loads(text)
        fallback = _action(raw.get("default_action", "deny"))
        defaults = cls().defaults
        if "defaults" in raw:
            defaults = _tool_policy(raw["defaults"], fallback)
        tools = {name: _tool_policy(section, fallback) for name, section in raw.get("tools", {}).items()}
        return cls(tools=tools, defaults=defaults)

    @classmethod
    def from_file(cls, path: str | Path) -> Policy:
        return cls.from_toml(Path(path).read_text(encoding="utf-8"))

    def check(self, tool: str, side_effect: bool, args: dict[str, Labeled], context: Label) -> Decision:
        """Decide whether ``tool`` may run with these labelled arguments.

        ``context`` is the planner's program-counter label: the join of everything
        the planner had seen when it chose this call (captures implicit flows).
        """
        policy = self.tools.get(tool)
        if policy is None:
            if not side_effect:
                return Decision(Action.ALLOW)
            policy = self.defaults

        violations: list[Violation] = []
        if policy.confirm_always:
            violations.append(
                Violation("confirm_always", f"{tool} always requires the user's approval", Action.CONFIRM)
            )
        if policy.require_trusted_context and not context.is_trusted:
            sources = ", ".join(sorted(context.sources)) or "unknown"
            violations.append(
                Violation(
                    "trusted_context",
                    f"the decision to call {tool} was influenced by untrusted data (from {sources})",
                    policy.action,
                )
            )

        names = list(args) if policy.require_trusted_args == "all" else list(policy.require_trusted_args)
        for name in names:
            if name in args and not args[name].label.is_trusted:
                sources = ", ".join(sorted(args[name].label.sources)) or "unknown"
                violations.append(
                    Violation("trusted_arg", f"argument '{name}' comes from untrusted data ({sources})", policy.action)
                )

        for rule in policy.flows:
            for name in rule.args:
                if name not in args or args[name].label.confidentiality <= rule.max_confidentiality:
                    continue
                if rule.unless_arg and rule.unless_arg in args:
                    dest = args[rule.unless_arg]
                    # The exemption only counts if the destination itself is trusted;
                    # otherwise the attacker could simply choose an allowed-looking one.
                    if dest.label.is_trusted and _matches(dest.value, rule.unless_matches):
                        continue
                level = args[name].label.confidentiality.name.lower()
                violations.append(
                    Violation(
                        "flow",
                        f"{level} data would flow into '{name}' of {tool}"
                        + (
                            f" (allowed only when '{rule.unless_arg}' is {', '.join(rule.unless_matches)})"
                            if rule.unless_arg
                            else ""
                        ),
                        rule.action,
                    )
                )

        for rule_d in policy.destinations:
            if rule_d.arg in args and not _matches(args[rule_d.arg].value, rule_d.matches):
                violations.append(
                    Violation(
                        "destination",
                        # Never echo the value: reasons go back to the planner, and the
                        # value may be attacker-controlled text.
                        f"'{rule_d.arg}' is outside the allowed destinations ({', '.join(rule_d.matches)})",
                        rule_d.action,
                    )
                )

        if not violations:
            return Decision(Action.ALLOW)
        return Decision(max(v.action for v in violations), tuple(violations))
